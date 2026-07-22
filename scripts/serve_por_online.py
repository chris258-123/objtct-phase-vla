"""Serve official or online-POR pi0.5 for the matched rollout smoke."""

from __future__ import annotations

import argparse
import atexit
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import tempfile
import threading
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from dry_run_por_stage3b import restore_adapter, sha256_file
from openpi.models import pi0_config
from openpi.policies import policy as policy_lib
from openpi.policies import policy_config
from openpi.serving import websocket_policy_server
from openpi.shared import image_tools
from openpi.shared import nnx_utils
from openpi.training import config as config_lib


EXPECTED_COMMON_SHA256 = {
    "phase": "95dd43a3a2230077dd7a5f17ccc019b9f2c180588f73b39ebccdb2984e0c356c",
    "detector": "a8b74f7ab690a7fcf294dfc91887f173324a6aab071bc8729460700dd3ed39d1",
}
EXPECTED_CONDITION_SHA256 = {
    "por_no_phase": {
        "router": "71e9e0491d8c822d44940aee826e7cfd2a053fb27e2cab8551c73c0c345bfebb",
    },
    "por_predicted_phase": {
        "router": "82b95b264ba816b3f7aec998f1244bf1cf0ed771cda1181728159bb2374df578",
    },
}
NOISE_PROTOCOL = "stage3e_matched_noise_v1"
SCENE_PREFIX = re.compile(r"^(?:kitchen|living room|study) scene\d+ ")


@nnx.jit
def embed_images(model, images):
    resized = image_tools.resize_with_pad(images, 224, 224)
    normalized = resized.astype(jnp.float32) / 127.5 - 1.0
    tokens, _ = model.PaliGemma.img(normalized, train=False)
    return tokens, jnp.mean(tokens, axis=1)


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


class MatchedNoisePolicy(policy_lib.BasePolicy):
    def __init__(self, policy):
        self.policy = policy

    @property
    def metadata(self):
        return self.policy.metadata

    def infer(self, obs: dict, *, noise=None):
        data = dict(obs)
        rollout_key = data.pop("rollout_key", None)
        noise_sha256 = None
        if rollout_key is not None:
            if noise is not None:
                raise ValueError("Matched rollout noise cannot be overridden")
            noise, noise_sha256 = matched_noise(str(rollout_key))
        result = self.policy.infer(data, noise=noise)
        if rollout_key is not None:
            result["matched_rollout_key"] = str(rollout_key)
            result["matched_noise_sha256"] = noise_sha256
            result["matched_noise_protocol"] = NOISE_PROTOCOL
        return result


class PersistentTorchHelper:
    def __init__(self, args):
        stderr_path = Path(args.work_dir) / "persistent_torch_helper.stderr.log"
        self.stderr_handle = stderr_path.open("a", encoding="utf-8")
        command = [
            str(args.torch_python), str(args.torch_helper),
            "--worker",
            "--condition", "predicted" if args.condition == "por_predicted_phase" else "no_phase",
            "--language-features", str(args.language_features),
            "--phase-checkpoint", str(args.phase_checkpoint),
            "--detector-checkpoint", str(args.detector_checkpoint),
            "--router-checkpoint", str(args.router_checkpoint),
            "--phase-code-dir", str(args.phase_code_dir),
            "--proposal-code-dir", str(args.proposal_code_dir),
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
            raise RuntimeError(f"Persistent torch helper failed to start: {ready}")
        atexit.register(self.close)

    def run(self, input_path: Path, output_path: Path) -> dict:
        request = json.dumps({"input": str(input_path), "output": str(output_path)})
        with self.lock:
            if self.process.poll() is not None:
                raise RuntimeError(f"Persistent torch helper exited with {self.process.returncode}")
            self.process.stdin.write(request + "\n")
            self.process.stdin.flush()
            response_line = self.process.stdout.readline()
        if not response_line:
            raise RuntimeError("Persistent torch helper closed stdout")
        response = json.loads(response_line)
        if response.get("status") != "PASS":
            raise RuntimeError(f"Persistent torch helper request failed: {response}")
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
        stderr_handle = getattr(self, "stderr_handle", None)
        if stderr_handle is not None and not stderr_handle.closed:
            stderr_handle.close()


class OnlinePorPolicy(policy_lib.BasePolicy):
    def __init__(self, policy, args, task_map):
        self.policy = policy
        self.args = args
        self.task_map = task_map
        self.request_index = 0
        self.telemetry = args.telemetry
        self.work_dir = Path(tempfile.mkdtemp(prefix=f"por_{args.condition}_", dir=args.work_dir))
        self.torch_worker = PersistentTorchHelper(args) if args.persistent_torch_helper else None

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
            raise ValueError(f"Unexpected POR history shapes: {base.shape}, {wrist.shape}, {states.shape}")
        prompt = normalize_prompt(str(data["prompt"]))
        if prompt not in self.task_map:
            raise KeyError(f"Prompt is absent from the frozen 40-task map: {prompt}")
        task_index = self.task_map[prompt]
        image_start = time.perf_counter()
        base_tokens, base_pooled = embed_images(self.policy._model, jnp.asarray(base))
        _, wrist_pooled = embed_images(self.policy._model, jnp.asarray(wrist))
        jax.block_until_ready(wrist_pooled)
        visual_history = np.stack((np.asarray(base_pooled), np.asarray(wrist_pooled)), axis=1)
        visual_history = visual_history[None].astype(np.float16).astype(np.float32)
        patch_tokens = np.asarray(base_tokens[-1:]).astype(np.float32)
        image_seconds = time.perf_counter() - image_start
        torch_input = self.work_dir / f"input_{self.request_index:04d}.npz"
        torch_output = self.work_dir / f"output_{self.request_index:04d}.npz"
        np.savez(
            torch_input,
            current_base=base[-1:],
            visual_history=visual_history,
            state_histories=states[None],
            task_indices=np.asarray([task_index], dtype=np.int64),
            patch_tokens=patch_tokens,
        )
        torch_start = time.perf_counter()
        if self.torch_worker is not None:
            helper_response = self.torch_worker.run(torch_input, torch_output)
        else:
            subprocess.run(
                [
                    str(self.args.torch_python), str(self.args.torch_helper),
                    "--condition", "predicted" if self.args.condition == "por_predicted_phase" else "no_phase",
                    "--input", str(torch_input), "--output", str(torch_output),
                    "--language-features", str(self.args.language_features),
                    "--phase-checkpoint", str(self.args.phase_checkpoint),
                    "--detector-checkpoint", str(self.args.detector_checkpoint),
                    "--router-checkpoint", str(self.args.router_checkpoint),
                    "--phase-code-dir", str(self.args.phase_code_dir),
                    "--proposal-code-dir", str(self.args.proposal_code_dir),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            helper_response = None
        torch_seconds = time.perf_counter() - torch_start
        with np.load(torch_output, allow_pickle=False) as upstream:
            data.update(
                por_visual_slots=upstream["visual"][0],
                por_geometry=upstream["geometry"][0],
                por_router_probabilities=upstream["router"][0],
                por_phase_probabilities=upstream["phase"][0],
                por_proposal_mask=upstream["mask"][0],
            )
            phase = upstream["phase"][0].astype(np.float32)
            router = upstream["router"][0].astype(np.float32)
        policy_start = time.perf_counter()
        result = self.policy.infer(data, noise=noise)
        if rollout_key is not None:
            result["matched_rollout_key"] = str(rollout_key)
            result["matched_noise_sha256"] = noise_sha256
            result["matched_noise_protocol"] = NOISE_PROTOCOL
        policy_seconds = time.perf_counter() - policy_start
        record = {
            "request": self.request_index,
            "image_seconds": image_seconds,
            "torch_seconds": torch_seconds,
            "policy_seconds": policy_seconds,
            "total_seconds": time.perf_counter() - started,
            "phase": phase.tolist(),
            "router_top_probability": float(router.max()),
            "finite_actions": bool(np.isfinite(result["actions"]).all()),
            "rollout_key": rollout_key,
            "noise_sha256": noise_sha256,
            "persistent_torch_helper": self.torch_worker is not None,
            "helper_wall_seconds": None if helper_response is None else helper_response["wall_seconds"],
        }
        with self.telemetry.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        torch_input.unlink(missing_ok=True)
        torch_output.unlink(missing_ok=True)
        self.request_index += 1
        return result


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", choices=("official_baseline", "por_no_phase", "por_predicted_phase"), required=True)
    parser.add_argument("--port", type=int, required=True)
    for name in (
        "checkpoint_dir", "adapter_checkpoint", "language_features", "phase_checkpoint",
        "detector_checkpoint", "router_checkpoint", "phase_code_dir", "proposal_code_dir",
        "proprio_dataset", "torch_python", "torch_helper", "work_dir", "telemetry",
    ):
        parser.add_argument("--" + name.replace("_", "-"), type=Path)
    parser.add_argument("--adapter-sha256")
    parser.add_argument("--persistent-torch-helper", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.checkpoint_dir is None:
        raise ValueError("--checkpoint-dir is required")
    base_config = config_lib.get_config("pi05_libero")
    if args.condition == "official_baseline":
        policy = policy_config.create_trained_policy(base_config, args.checkpoint_dir)
        policy = MatchedNoisePolicy(policy)
    else:
        required = (
            args.adapter_checkpoint, args.language_features, args.phase_checkpoint, args.detector_checkpoint,
            args.router_checkpoint, args.phase_code_dir, args.proposal_code_dir, args.proprio_dataset,
            args.torch_python, args.torch_helper, args.work_dir, args.telemetry,
        )
        if any(value is None for value in required):
            raise ValueError("POR server arguments are incomplete")
        actual_hashes = {
            "phase": sha256_file(args.phase_checkpoint),
            "detector": sha256_file(args.detector_checkpoint),
            "router": sha256_file(args.router_checkpoint),
            "adapter": sha256_file(args.adapter_checkpoint),
        }
        if args.adapter_sha256 is None:
            raise ValueError("--adapter-sha256 is required for a POR condition")
        expected_hashes = EXPECTED_COMMON_SHA256 | EXPECTED_CONDITION_SHA256[args.condition]
        if {name: actual_hashes[name] for name in expected_hashes} != expected_hashes:
            raise ValueError(f"Frozen checkpoint hashes differ: {actual_hashes}")
        if actual_hashes["adapter"] != args.adapter_sha256:
            raise ValueError(f"Adapter hash differs: {actual_hashes['adapter']}")
        model_config = pi0_config.Pi0Config(
            pi05=True, action_horizon=10, discrete_state_input=False,
            train_spatial_augmentation=False, por=True,
        )
        train_config = dataclasses.replace(base_config, model=model_config)
        policy = policy_config.create_trained_policy(train_config, args.checkpoint_dir)
        trainable_filter = nnx.All(nnx.Param, nnx.Not(model_config.get_freeze_filter()))
        restore_adapter(policy._model, args.adapter_checkpoint, trainable_filter)
        # Policy constructs a module_jit sampler that freezes state at creation.
        # Rebind only after adapter restore or inference silently uses zero-init POR.
        policy._sample_actions = nnx_utils.module_jit(policy._model.sample_actions)
        proprio = np.load(args.proprio_dataset, allow_pickle=False)
        task_map = {
            task_language_from_dataset_name(name): index
            for index, name in enumerate(proprio["task_names"])
        }
        if len(task_map) != 40:
            raise ValueError(f"Frozen task-language map has {len(task_map)} unique entries, expected 40")
        args.work_dir.mkdir(parents=True, exist_ok=True)
        args.telemetry.parent.mkdir(parents=True, exist_ok=True)
        policy = OnlinePorPolicy(policy, args, task_map)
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
