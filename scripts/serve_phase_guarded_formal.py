"""Serve the selected guarded Phase adapter on the verified frozen 30k baseline."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import flax.nnx as nnx
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from serve_phase_moe_formal import MatchedBaselinePolicy
from serve_phase_moe_formal import PersistentPhaseWorker
from serve_phase_moe_formal import embed_images
from serve_phase_moe_formal import matched_noise
from serve_phase_moe_formal import normalize_prompt
from serve_phase_moe_formal import sha256_file
from serve_phase_moe_formal import task_language_from_dataset_name

from openpi import transforms
from openpi.policies import policy as policy_lib
from openpi.policies import policy_config
from openpi.serving import websocket_policy_server
from openpi.shared import nnx_utils
from openpi.training import checkpoints
from openpi.training import config as config_lib
from openpi.training import evidence


def load_selected_manifest(args: argparse.Namespace) -> dict:
    if sha256_file(args.selection_manifest) != args.selection_manifest_sha256:
        raise ValueError("Selection manifest SHA-256 differs")
    selection = json.loads(args.selection_manifest.read_text(encoding="utf-8"))
    if selection.get("status") != "PASS" or not selection.get("rollout_eligible"):
        raise ValueError("Selection manifest is not rollout eligible")
    if selection.get("rollouts_observed_before_selection") != 0:
        raise ValueError("Candidate was not selected before rollout")
    if Path(selection["selected_ema_adapter"]).resolve() != args.adapter.resolve():
        raise ValueError("Requested adapter differs from selected adapter")
    if sha256_file(args.adapter) != selection["selected_ema_adapter_file_sha256"]:
        raise ValueError("Selected adapter file SHA-256 differs")
    return selection


def load_guarded_model(config, selection: dict):
    initialized = config.model.create(jax.random.key(0))
    graphdef, state = nnx.split(initialized)
    merged = config.weight_loader.load(state.to_pure_dict())
    state.replace_by_pure_dict(merged)
    state = nnx_utils.state_map(
        state,
        config.freeze_filter,
        lambda variable: variable.replace(variable.value.astype(jnp.bfloat16)),
    )

    pure = state.to_pure_dict()
    flat = flax.traverse_util.flatten_dict(pure, sep="/")
    expected = set(
        flax.traverse_util.flatten_dict(state.filter(config.trainable_filter).to_pure_dict(), sep="/")
    )
    with np.load(selection["selected_ema_adapter"], allow_pickle=False) as adapter:
        actual = set(adapter.files)
        if actual != expected:
            raise ValueError(f"Adapter paths differ: missing={sorted(expected - actual)}, extra={sorted(actual - expected)}")
        for path in sorted(expected):
            value = np.asarray(adapter[path])
            reference = flat[path]
            if value.shape != reference.shape:
                raise ValueError(f"Adapter shape differs at {path}: {value.shape} != {reference.shape}")
            flat[path] = value.astype(reference.dtype)
    state.replace_by_pure_dict(flax.traverse_util.unflatten_dict(flat, sep="/"))

    adapter_fingerprint = evidence.fingerprint_trainable_params(state, config.trainable_filter)
    if adapter_fingerprint["sha256"] != selection["selected_ema_adapter_parameter_sha256"]:
        raise ValueError("Loaded adapter parameter fingerprint differs")
    frozen_fingerprint = evidence.fingerprint_frozen_params(state, config.freeze_filter)
    if frozen_fingerprint["sha256"] != selection["selected_frozen_parameter_sha256"]:
        raise ValueError("Loaded frozen baseline fingerprint differs")
    return nnx.merge(graphdef, state), adapter_fingerprint, frozen_fingerprint


def create_guarded_policy(config, checkpoint_dir: Path, selection: dict):
    model, adapter_fingerprint, frozen_fingerprint = load_guarded_model(config, selection)
    data_config = config.data.create(config.assets_dirs, config.model)
    if data_config.asset_id is None:
        raise ValueError("Asset ID is required")
    norm_stats = checkpoints.load_norm_stats(checkpoint_dir / "assets", data_config.asset_id)
    policy = policy_lib.Policy(
        model,
        transforms=[
            transforms.InjectDefaultPrompt(None),
            *data_config.data_transforms.inputs,
            transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
        output_transforms=[
            *data_config.model_transforms.outputs,
            transforms.Unnormalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.data_transforms.outputs,
        ],
        metadata=config.policy_metadata,
    )
    return policy, adapter_fingerprint, frozen_fingerprint


class GuardedPhasePolicy(policy_lib.BasePolicy):
    def __init__(self, policy, args: argparse.Namespace, task_map: dict[str, int]) -> None:
        self.policy = policy
        self.args = args
        self.task_map = task_map
        self.request_index = 0
        self.work_dir = Path(tempfile.mkdtemp(prefix="phase_guarded_", dir=args.work_dir))
        self.worker = None if args.condition in ("phase_guarded_uniform", "phase_guarded_bypass") else PersistentPhaseWorker(args)

    @property
    def metadata(self):
        return self.policy.metadata

    def infer(self, obs: dict, *, noise=None):
        started = time.perf_counter()
        data = dict(obs)
        history = data.pop("por_history")
        rollout_key = data.pop("rollout_key", None)
        noise_sha256 = None
        if rollout_key is not None:
            if noise is not None:
                raise ValueError("Matched rollout noise cannot be overridden")
            noise, noise_sha256 = matched_noise(str(rollout_key))

        base = np.asarray(history["base"], dtype=np.uint8)
        wrist = np.asarray(history["wrist"], dtype=np.uint8)
        states = np.asarray(history["state"], dtype=np.float32)
        if base.shape != (8, 256, 256, 3) or wrist.shape != base.shape or states.shape != (8, 8):
            raise ValueError(f"Unexpected Phase history shapes: {base.shape}, {wrist.shape}, {states.shape}")
        prompt = normalize_prompt(str(data["prompt"]))
        if prompt not in self.task_map:
            raise KeyError(f"Prompt is absent from the frozen 40-task map: {prompt}")

        image_start = time.perf_counter()
        base_pooled = embed_images(self.policy._model, jnp.asarray(base))  # noqa: SLF001
        wrist_pooled = embed_images(self.policy._model, jnp.asarray(wrist))  # noqa: SLF001
        jax.block_until_ready(wrist_pooled)
        visual_history = np.stack((np.asarray(base_pooled), np.asarray(wrist_pooled)), axis=1)
        visual_history = visual_history[None].astype(np.float16).astype(np.float32)
        image_seconds = time.perf_counter() - image_start

        helper_seconds = 0.0
        if self.worker is None:
            phase = np.full(4, 0.25, dtype=np.float32)
        else:
            worker_input = self.work_dir / f"input_{self.request_index:05d}.npz"
            worker_output = self.work_dir / f"output_{self.request_index:05d}.npz"
            np.savez(
                worker_input,
                visual_history=visual_history,
                state_histories=states[None],
                task_indices=np.asarray([self.task_map[prompt]], dtype=np.int64),
            )
            helper = self.worker.run(worker_input, worker_output)
            helper_seconds = float(helper["wall_seconds"])
            with np.load(worker_output, allow_pickle=False) as output:
                phase = output["phase"][0].astype(np.float32)
            worker_input.unlink(missing_ok=True)
            worker_output.unlink(missing_ok=True)
        if phase.shape != (4,) or not np.isfinite(phase).all() or not np.isclose(phase.sum(), 1.0, atol=2e-3):
            raise ValueError(f"Invalid Phase probabilities: {phase}")
        data["por_phase_probabilities"] = phase

        policy_start = time.perf_counter()
        result = self.policy.infer(data, noise=noise)
        policy_seconds = time.perf_counter() - policy_start
        if rollout_key is not None:
            result.update(
                matched_rollout_key=str(rollout_key),
                matched_noise_sha256=noise_sha256,
                matched_noise_protocol="stage3e_matched_noise_v1",
            )
        record = {
            "request": self.request_index,
            "condition": self.args.condition,
            "rollout_key": rollout_key,
            "noise_sha256": noise_sha256,
            "phase": phase.tolist(),
            "phase_argmax": int(np.argmax(phase)),
            "image_seconds": image_seconds,
            "phase_worker_seconds": helper_seconds,
            "policy_seconds": policy_seconds,
            "total_seconds": time.perf_counter() - started,
            "finite_actions": bool(np.isfinite(result["actions"]).all()),
        }
        with self.args.telemetry.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        self.request_index += 1
        return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--condition",
        choices=("baseline_30k", "phase_guarded_predicted", "phase_guarded_uniform", "phase_guarded_bypass"),
        required=True,
    )
    parser.add_argument("--port", type=int, required=True)
    for name in (
        "checkpoint_dir", "adapter", "selection_manifest", "language_features", "phase_checkpoint",
        "phase_code_dir", "proprio_dataset", "torch_python", "phase_worker", "work_dir", "telemetry",
    ):
        parser.add_argument("--" + name.replace("_", "-"), type=Path)
    parser.add_argument("--selection-manifest-sha256")
    parser.add_argument("--phase-checkpoint-sha256")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.checkpoint_dir is None:
        raise ValueError("--checkpoint-dir is required")
    if args.condition == "baseline_30k":
        config = config_lib.get_config("pi05_libero_matched_flow")
        policy = MatchedBaselinePolicy(policy_config.create_trained_policy(config, args.checkpoint_dir))
        readiness = {}
    else:
        required = (
            args.adapter, args.selection_manifest, args.language_features, args.phase_checkpoint,
            args.phase_code_dir, args.proprio_dataset, args.torch_python, args.phase_worker,
            args.work_dir, args.telemetry,
        )
        if any(value is None for value in required):
            raise ValueError("Guarded Phase server arguments are incomplete")
        if args.selection_manifest_sha256 is None or args.phase_checkpoint_sha256 is None:
            raise ValueError("Selection and Phase checkpoint SHA-256 values are required")
        if sha256_file(args.phase_checkpoint) != args.phase_checkpoint_sha256:
            raise ValueError("Phase checkpoint SHA-256 differs")
        selection = load_selected_manifest(args)
        config = config_lib.get_config("phase_guarded_pi05_libero_matched_flow")
        policy, adapter_fingerprint, frozen_fingerprint = create_guarded_policy(
            config, args.checkpoint_dir, selection
        )
        if args.condition == "phase_guarded_bypass":
            adapter = policy._model.phase_guarded_adapter  # noqa: SLF001
            adapter.expert_output_kernel.value = jnp.zeros_like(adapter.expert_output_kernel.value)
            adapter.expert_output_bias.value = jnp.zeros_like(adapter.expert_output_bias.value)
            policy._sample_actions = nnx_utils.module_jit(policy._model.sample_actions)  # noqa: SLF001
        proprio = np.load(args.proprio_dataset, allow_pickle=False)
        task_map = {
            task_language_from_dataset_name(name): index
            for index, name in enumerate(proprio["task_names"])
        }
        if len(task_map) != 40:
            raise ValueError(f"Frozen task-language map has {len(task_map)} entries, expected 40")
        args.work_dir.mkdir(parents=True, exist_ok=True)
        args.telemetry.parent.mkdir(parents=True, exist_ok=True)
        policy = GuardedPhasePolicy(policy, args, task_map)
        readiness = {
            "adapter_parameter_sha256": adapter_fingerprint["sha256"],
            "frozen_parameter_sha256": frozen_fingerprint["sha256"],
        }
    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=args.port,
        metadata=policy.metadata,
    )
    print(json.dumps({"status": "READY", "condition": args.condition, "port": args.port, **readiness}), flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
