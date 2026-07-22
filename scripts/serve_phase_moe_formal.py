"""Serve the matched 30k baseline or Object-free Phase-MoE policy."""

from __future__ import annotations

import argparse
import atexit
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from openpi.policies import policy as policy_lib
from openpi.policies import policy_config
from openpi.serving import websocket_policy_server
from openpi.shared import image_tools
from openpi.shared import nnx_utils
from openpi.training import config as config_lib


NOISE_PROTOCOL = "stage3e_matched_noise_v1"
SCENE_PREFIX = re.compile(r"^(?:kitchen|living room|study) scene\d+ ")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@nnx.jit
def embed_images(model, images):
    resized = image_tools.resize_with_pad(images, 224, 224)
    normalized = resized.astype(jnp.float32) / 127.5 - 1.0
    tokens, _ = model.PaliGemma.img(normalized, train=False)
    return jnp.mean(tokens, axis=1)


def normalize_prompt(value: str) -> str:
    return " ".join(value.lower().replace("_", " ").split())


def task_language_from_dataset_name(value: str) -> str:
    normalized = normalize_prompt(str(value).split("::", 1)[1])
    return SCENE_PREFIX.sub("", normalized)


def matched_noise(rollout_key: str) -> tuple[np.ndarray, str]:
    digest = hashlib.sha256(f"{NOISE_PROTOCOL}|{rollout_key}".encode()).digest()
    seed = int.from_bytes(digest[:8], "little")
    noise = np.random.default_rng(seed).standard_normal((10, 32), dtype=np.float32)
    return noise, hashlib.sha256(noise.tobytes()).hexdigest()


class MatchedBaselinePolicy(policy_lib.BasePolicy):
    def __init__(self, policy):
        self.policy = policy

    @property
    def metadata(self):
        return self.policy.metadata

    def infer(self, obs: dict, *, noise=None):
        data = dict(obs)
        data.pop("por_history", None)
        rollout_key = data.pop("rollout_key", None)
        noise_sha256 = None
        if rollout_key is not None:
            if noise is not None:
                raise ValueError("Matched rollout noise cannot be overridden")
            noise, noise_sha256 = matched_noise(str(rollout_key))
        result = self.policy.infer(data, noise=noise)
        if rollout_key is not None:
            result.update(
                matched_rollout_key=str(rollout_key),
                matched_noise_sha256=noise_sha256,
                matched_noise_protocol=NOISE_PROTOCOL,
            )
        return result


class PersistentPhaseWorker:
    def __init__(self, args: argparse.Namespace) -> None:
        self.stderr_handle = (args.work_dir / "phase_worker.stderr.log").open("a", encoding="utf-8")
        command = [
            str(args.torch_python),
            str(args.phase_worker),
            "--worker",
            "--language-features", str(args.language_features),
            "--phase-checkpoint", str(args.phase_checkpoint),
            "--phase-code-dir", str(args.phase_code_dir),
        ]
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.stderr_handle,
            text=True,
            bufsize=1,
        )
        self.lock = threading.Lock()
        ready_line = self.process.stdout.readline()
        ready = json.loads(ready_line) if ready_line else {}
        if ready.get("status") != "READY":
            self.close()
            raise RuntimeError(f"Phase worker failed to start: {ready}")
        atexit.register(self.close)

    def run(self, input_path: Path, output_path: Path) -> dict:
        request = json.dumps({"input": str(input_path), "output": str(output_path)})
        with self.lock:
            if self.process.poll() is not None:
                raise RuntimeError(f"Phase worker exited with {self.process.returncode}")
            self.process.stdin.write(request + "\n")
            self.process.stdin.flush()
            response_line = self.process.stdout.readline()
        response = json.loads(response_line) if response_line else {}
        if response.get("status") != "PASS":
            raise RuntimeError(f"Phase worker request failed: {response}")
        return response

    def close(self) -> None:
        process = getattr(self, "process", None)
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
        handle = getattr(self, "stderr_handle", None)
        if handle is not None and not handle.closed:
            handle.close()


class PhaseMoePolicy(policy_lib.BasePolicy):
    def __init__(self, policy, args: argparse.Namespace, task_map: dict[str, int]) -> None:
        self.policy = policy
        self.args = args
        self.task_map = task_map
        self.request_index = 0
        self.work_dir = Path(tempfile.mkdtemp(prefix="phase_moe_", dir=args.work_dir))
        self.worker = (
            None
            if args.condition in ("phase_moe_uniform", "phase_moe_bypass")
            else PersistentPhaseWorker(args)
        )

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
        base_pooled = embed_images(self.policy._model, jnp.asarray(base))
        wrist_pooled = embed_images(self.policy._model, jnp.asarray(wrist))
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
                matched_noise_protocol=NOISE_PROTOCOL,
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
        choices=("baseline_30k", "phase_moe_predicted", "phase_moe_uniform", "phase_moe_bypass"),
        required=True,
    )
    parser.add_argument("--port", type=int, required=True)
    for name in (
        "checkpoint_dir", "language_features", "phase_checkpoint", "phase_code_dir",
        "proprio_dataset", "torch_python", "phase_worker", "work_dir", "telemetry",
    ):
        parser.add_argument("--" + name.replace("_", "-"), type=Path)
    parser.add_argument("--phase-checkpoint-sha256")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.checkpoint_dir is None:
        raise ValueError("--checkpoint-dir is required")
    if args.condition == "baseline_30k":
        config = config_lib.get_config("pi05_libero_matched_flow")
        policy = MatchedBaselinePolicy(policy_config.create_trained_policy(config, args.checkpoint_dir))
    else:
        required = (
            args.language_features, args.phase_checkpoint, args.phase_code_dir, args.proprio_dataset,
            args.torch_python, args.phase_worker, args.work_dir, args.telemetry,
        )
        if any(value is None for value in required):
            raise ValueError("Phase-MoE server arguments are incomplete")
        if args.phase_checkpoint_sha256 is None:
            raise ValueError("--phase-checkpoint-sha256 is required")
        actual_phase_sha = sha256_file(args.phase_checkpoint)
        if actual_phase_sha != args.phase_checkpoint_sha256:
            raise ValueError(f"Phase checkpoint hash differs: {actual_phase_sha}")
        config = config_lib.get_config("phase_moe_pi05_libero_matched_flow")
        policy = policy_config.create_trained_policy(config, args.checkpoint_dir)
        if args.condition == "phase_moe_bypass":
            adapter = policy._model.phase_moe_adapter
            adapter.expert_output_kernel.value = jnp.zeros_like(adapter.expert_output_kernel.value)
            adapter.expert_output_bias.value = jnp.zeros_like(adapter.expert_output_bias.value)
            policy._sample_actions = nnx_utils.module_jit(policy._model.sample_actions)
        proprio = np.load(args.proprio_dataset, allow_pickle=False)
        task_map = {
            task_language_from_dataset_name(name): index
            for index, name in enumerate(proprio["task_names"])
        }
        if len(task_map) != 40:
            raise ValueError(f"Frozen task-language map has {len(task_map)} entries, expected 40")
        args.work_dir.mkdir(parents=True, exist_ok=True)
        args.telemetry.parent.mkdir(parents=True, exist_ok=True)
        policy = PhaseMoePolicy(policy, args, task_map)
    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=args.port,
        metadata=policy.metadata,
    )
    print(json.dumps({"status": "READY", "condition": args.condition, "port": args.port}), flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
