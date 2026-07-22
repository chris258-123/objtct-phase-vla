"""Serve the confirmed Phase-token adapter on the frozen 30k baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import flax.nnx as nnx
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np

from serve_phase_guarded_formal import GuardedPhasePolicy
from serve_phase_guarded_formal import sha256_file
from serve_phase_guarded_formal import task_language_from_dataset_name

from openpi import transforms
from openpi.policies import policy as policy_lib
from openpi.serving import websocket_policy_server
from openpi.shared import nnx_utils
from openpi.training import checkpoints
from openpi.training import config as config_lib
from openpi.training import evidence


def load_selection(args: argparse.Namespace) -> dict:
    if sha256_file(args.selection_manifest) != args.selection_manifest_sha256:
        raise ValueError("Selection manifest SHA-256 differs")
    selection = json.loads(args.selection_manifest.read_text(encoding="utf-8"))
    if selection.get("status") != "PASS" or not selection.get("rollout_eligible"):
        raise ValueError("Selection manifest is not rollout eligible")
    if selection.get("rollouts_observed_before_selection") != 0:
        raise ValueError("Candidate was not selected before rollout")
    if Path(selection["selected_ema_adapter"]).resolve() != args.adapter.resolve():
        raise ValueError("Requested adapter differs from the selected adapter")
    if sha256_file(args.adapter) != selection["selected_ema_adapter_file_sha256"]:
        raise ValueError("Selected adapter file SHA-256 differs")
    return selection


def load_model(config, selection: dict):
    initialized = config.model.create(jax.random.key(0))
    graphdef, state = nnx.split(initialized)
    state.replace_by_pure_dict(config.weight_loader.load(state.to_pure_dict()))
    state = nnx_utils.state_map(
        state,
        config.freeze_filter,
        lambda variable: variable.replace(variable.value.astype(jnp.bfloat16)),
    )
    pure = state.to_pure_dict()
    flat = flax.traverse_util.flatten_dict(pure, sep="/")
    expected = set(flax.traverse_util.flatten_dict(state.filter(config.trainable_filter).to_pure_dict(), sep="/"))
    with np.load(selection["selected_ema_adapter"], allow_pickle=False) as adapter:
        if set(adapter.files) != expected:
            raise ValueError("Adapter parameter paths differ from the Phase-token config")
        for path in expected:
            flat[path] = np.asarray(adapter[path]).astype(flat[path].dtype)
    state.replace_by_pure_dict(flax.traverse_util.unflatten_dict(flat, sep="/"))
    adapter_fingerprint = evidence.fingerprint_trainable_params(state, config.trainable_filter)
    frozen_fingerprint = evidence.fingerprint_frozen_params(state, config.freeze_filter)
    if adapter_fingerprint["sha256"] != selection["selected_ema_adapter_parameter_sha256"]:
        raise ValueError("Loaded adapter parameter fingerprint differs")
    if frozen_fingerprint["sha256"] != selection["selected_frozen_parameter_sha256"]:
        raise ValueError("Loaded frozen baseline fingerprint differs")
    return nnx.merge(graphdef, state), adapter_fingerprint, frozen_fingerprint


def create_policy(config, checkpoint_dir: Path, selection: dict):
    model, adapter_fingerprint, frozen_fingerprint = load_model(config, selection)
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", choices=("phase_token_predicted",), required=True)
    parser.add_argument("--port", type=int, required=True)
    for name in (
        "checkpoint_dir", "adapter", "selection_manifest", "language_features", "phase_checkpoint",
        "phase_code_dir", "proprio_dataset", "torch_python", "phase_worker", "work_dir", "telemetry",
    ):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--selection-manifest-sha256", required=True)
    parser.add_argument("--phase-checkpoint-sha256", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if sha256_file(args.phase_checkpoint) != args.phase_checkpoint_sha256:
        raise ValueError("Phase checkpoint SHA-256 differs")
    selection = load_selection(args)
    config = config_lib.get_config("phase_token_pi05_libero_matched_flow")
    policy, adapter_fingerprint, frozen_fingerprint = create_policy(config, args.checkpoint_dir, selection)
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
    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=args.port,
        metadata=policy.metadata,
    )
    print(
        json.dumps(
            {
                "status": "READY",
                "condition": args.condition,
                "port": args.port,
                "adapter_parameter_sha256": adapter_fingerprint["sha256"],
                "frozen_parameter_sha256": frozen_fingerprint["sha256"],
            }
        ),
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
