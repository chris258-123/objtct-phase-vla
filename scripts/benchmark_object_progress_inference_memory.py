#!/usr/bin/env python3
"""Cold-process GPU memory benchmark for Object-Progress online inference."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from typing import Any

ARMS = ("native", "history_batch8", "history_microbatch2", "history_microbatch1")
WORKTREE_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = WORKTREE_ROOT / "src"
DEFAULT_NATIVE_CHECKPOINT = os.environ.get("PI05_LIBERO_CHECKPOINT")
DEFAULT_OBJECT_PROGRESS_CHECKPOINT = os.environ.get("OBJECT_PROGRESS_CHECKPOINT")


def _json_dump(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _memory_stats(jax: Any) -> dict[str, int]:
    stats = jax.devices()[0].memory_stats() or {}
    return {
        key: int(value)
        for key, value in stats.items()
        if isinstance(value, int) and not isinstance(value, bool)
    }


def _synchronize_tree(jax: Any, value: Any) -> Any:
    return jax.tree.map(lambda leaf: jax.block_until_ready(leaf), value)


def _synthetic_observation(np: Any) -> dict[str, Any]:
    rng = np.random.default_rng(20260728)
    return {
        "observation/image": rng.integers(0, 256, (256, 256, 3), dtype=np.uint8),
        "observation/wrist_image": rng.integers(0, 256, (256, 256, 3), dtype=np.uint8),
        "observation/state": np.asarray([0.1, -0.1, 0.2, 0.0, 0.1, -0.1, 0.02, 0.02], dtype=np.float32),
        "prompt": "pick up the black bowl and place it on the plate",
    }


def _synthetic_progress(np: Any) -> dict[str, Any]:
    role_probabilities = np.zeros((3, 17), dtype=np.float32)
    role_probabilities[:, -1] = 1.0
    return {
        "progress_phase_probabilities": np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        "progress_role_probabilities": role_probabilities,
        "progress_visual_slots": np.zeros((16, 2048), dtype=np.float32),
        "progress_geometry": np.zeros((16, 8), dtype=np.float32),
        "progress_slot_mask": np.zeros((16,), dtype=np.bool_),
    }


def _encode_microbatched(model: Any, base: Any, wrist: Any, microbatch_size: int) -> tuple[Any, Any]:
    import jax
    import jax.numpy as jnp
    import numpy as np

    from openpi.policies.object_progress_online import _embed_images

    base_pooled_parts = []
    wrist_pooled_parts = []
    last_base_tokens = None
    for start in range(0, base.shape[0], microbatch_size):
        stop = min(start + microbatch_size, base.shape[0])
        base_tokens, base_pooled = _embed_images(model, jnp.asarray(base[start:stop]))
        _, wrist_pooled = _embed_images(model, jnp.asarray(wrist[start:stop]))
        jax.block_until_ready(wrist_pooled)
        base_pooled_parts.append(np.asarray(base_pooled))
        wrist_pooled_parts.append(np.asarray(wrist_pooled))
        last_base_tokens = np.asarray(base_tokens[-1])

    assert last_base_tokens is not None
    base_pooled = np.concatenate(base_pooled_parts, axis=0)
    wrist_pooled = np.concatenate(wrist_pooled_parts, axis=0)
    visual_history = np.stack((base_pooled, wrist_pooled), axis=1)
    return visual_history.astype(np.float16).astype(np.float32), last_base_tokens.astype(np.float32)


def _run_child(args: argparse.Namespace) -> dict[str, Any]:
    # These imports must remain inside the child after allocator environment
    # variables have been set by the parent process.
    sys.path.insert(0, str(SRC_ROOT))
    import jax
    import numpy as np

    from openpi.policies import object_progress_online
    from openpi.policies import policy_config
    from openpi.training import config as config_lib

    started = time.perf_counter()
    report: dict[str, Any] = {
        "schema": "object_progress_inference_memory_arm_v1",
        "arm": args.arm,
        "status": "RUNNING",
        "pid": os.getpid(),
        "allocator_environment": {
            name: os.environ.get(name)
            for name in (
                "XLA_PYTHON_CLIENT_MEM_FRACTION",
                "XLA_PYTHON_CLIENT_PREALLOCATE",
                "XLA_PYTHON_CLIENT_ALLOCATOR",
            )
        },
        "jax_version": jax.__version__,
        "jax_device": str(jax.devices()[0]),
        "memory_initial": _memory_stats(jax),
    }
    try:
        load_started = time.perf_counter()
        if args.arm == "native":
            train_config = config_lib.get_config("pi05_libero")
            checkpoint = args.native_checkpoint
        else:
            base_config = config_lib.get_config("pi05_libero")
            model_config = dataclasses.replace(
                base_config.model,
                pi05=True,
                object_progress_conditioning=True,
                por=False,
                phase_only=False,
                phase_moe=False,
                phase_guarded=False,
                phase_token=False,
                torfa=False,
                train_spatial_augmentation=False,
            )
            train_config = dataclasses.replace(base_config, model=model_config)
            checkpoint = args.object_progress_checkpoint
        policy = policy_config.create_trained_policy(train_config, checkpoint)
        report["checkpoint"] = str(checkpoint.resolve())
        report["load_seconds"] = time.perf_counter() - load_started
        report["memory_after_load"] = _memory_stats(jax)

        observation = _synthetic_observation(np)
        fixed_noise = np.zeros((10, train_config.model.action_dim), dtype=np.float32)

        if args.arm != "native":
            rng = np.random.default_rng(20260728)
            base = rng.integers(0, 256, (8, 256, 256, 3), dtype=np.uint8)
            wrist = rng.integers(0, 256, (8, 256, 256, 3), dtype=np.uint8)
            if args.arm == "history_batch8":
                encode = object_progress_online.SiglipHistoryEncoder(policy._model)  # noqa: SLF001
            else:
                microbatch_size = 2 if args.arm == "history_microbatch2" else 1

                def encode(base_images: Any, wrist_images: Any) -> tuple[Any, Any]:
                    return _encode_microbatched(policy._model, base_images, wrist_images, microbatch_size)  # noqa: SLF001

            history_times = []
            visual_history = None
            patch_tokens = None
            for _ in range(args.repeats):
                encode_started = time.perf_counter()
                visual_history, patch_tokens = encode(base, wrist)
                history_times.append(time.perf_counter() - encode_started)
            assert visual_history is not None
            assert patch_tokens is not None
            report["history_seconds"] = history_times
            report["history_shapes"] = {
                "visual_history": list(visual_history.shape),
                "patch_tokens": list(patch_tokens.shape),
            }
            report["memory_after_history"] = _memory_stats(jax)
            np.savez(
                args.output_dir / f"{args.arm}_history_outputs.npz",
                visual_history=visual_history,
                patch_tokens=patch_tokens,
            )
            observation.update(_synthetic_progress(np))

        action_times = []
        action_result = None
        for _ in range(args.repeats):
            infer_started = time.perf_counter()
            action_result = policy.infer(observation, noise=fixed_noise)
            _synchronize_tree(jax, action_result)
            action_times.append(time.perf_counter() - infer_started)
        assert action_result is not None
        report["action_seconds"] = action_times
        report["action_shape"] = list(np.asarray(action_result["actions"]).shape)
        report["action_finite"] = bool(np.all(np.isfinite(action_result["actions"])))
        report["memory_final"] = _memory_stats(jax)
        report["status"] = "PASS"
    except BaseException as error:
        report["status"] = "FAIL"
        report["error_type"] = type(error).__name__
        report["error"] = str(error)
        report["traceback"] = traceback.format_exc()
        try:
            report["memory_at_failure"] = _memory_stats(jax)
        except BaseException as stats_error:
            report["memory_stats_error"] = repr(stats_error)
    report["wall_seconds"] = time.perf_counter() - started
    _json_dump(args.output, report)
    return report


def _gpu_used_mib_for_pid(pid: int) -> int | None:
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        return None
    for line in completed.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) == 2 and fields[0] == str(pid):
            try:
                return int(fields[1])
            except ValueError:
                return None
    return 0


def _run_parent(args: argparse.Namespace) -> dict[str, Any]:
    import numpy as np

    args.output_dir.mkdir(parents=True, exist_ok=True)
    arms = []
    for arm in ARMS:
        output = args.output_dir / f"{arm}.json"
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--arm",
            arm,
            "--output-dir",
            str(args.output_dir),
            "--output",
            str(output),
            "--native-checkpoint",
            str(args.native_checkpoint),
            "--object-progress-checkpoint",
            str(args.object_progress_checkpoint),
            "--repeats",
            str(args.repeats),
        ]
        environment = os.environ.copy()
        environment.update(
            {
                "XLA_PYTHON_CLIENT_MEM_FRACTION": str(args.memory_fraction),
                "XLA_PYTHON_CLIENT_PREALLOCATE": "true",
            }
        )
        environment.pop("XLA_PYTHON_CLIENT_ALLOCATOR", None)
        process = subprocess.Popen(command, env=environment)
        nvidia_smi_peak_mib = 0
        while process.poll() is None:
            used = _gpu_used_mib_for_pid(process.pid)
            if used is not None:
                nvidia_smi_peak_mib = max(nvidia_smi_peak_mib, used)
            time.sleep(args.poll_seconds)
        return_code = process.wait()
        if output.exists():
            arm_report = json.loads(output.read_text(encoding="utf-8"))
        else:
            arm_report = {
                "schema": "object_progress_inference_memory_arm_v1",
                "arm": arm,
                "status": "CRASH",
                "error": "Child exited without writing an arm report",
            }
        arm_report["return_code"] = return_code
        arm_report["nvidia_smi_peak_mib"] = nvidia_smi_peak_mib
        _json_dump(output, arm_report)
        arms.append(arm_report)

    equivalence: dict[str, Any] = {}
    reference_path = args.output_dir / "history_batch8_history_outputs.npz"
    if reference_path.exists():
        with np.load(reference_path, allow_pickle=False) as reference_archive:
            reference = {name: np.asarray(reference_archive[name]) for name in reference_archive.files}
        for arm in ("history_microbatch2", "history_microbatch1"):
            candidate_path = args.output_dir / f"{arm}_history_outputs.npz"
            if not candidate_path.exists():
                equivalence[arm] = {"status": "NOT_AVAILABLE"}
                continue
            with np.load(candidate_path, allow_pickle=False) as candidate_archive:
                candidate = {name: np.asarray(candidate_archive[name]) for name in candidate_archive.files}
            field_results = {}
            for name in sorted(reference):
                difference = np.abs(reference[name] - candidate[name])
                field_results[name] = {
                    "exact": bool(np.array_equal(reference[name], candidate[name])),
                    "max_abs_error": float(np.max(difference)),
                    "mean_abs_error": float(np.mean(difference)),
                }
            exact = all(field["exact"] for field in field_results.values())
            equivalence[arm] = {
                "status": "EXACT" if exact else "NUMERICAL_DIFFERENCE",
                "fields": field_results,
            }

    result = {
        "schema": "object_progress_inference_memory_benchmark_v1",
        "status": "PASS" if all(arm["status"] == "PASS" for arm in arms) else "FAIL",
        "memory_fraction": args.memory_fraction,
        "preallocate": True,
        "repeats": args.repeats,
        "arms": arms,
        "history_equivalence": equivalence,
    }
    _json_dump(args.output_dir / "summary.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("all", *ARMS), default="all")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--native-checkpoint", type=Path, default=DEFAULT_NATIVE_CHECKPOINT)
    parser.add_argument("--object-progress-checkpoint", type=Path, default=DEFAULT_OBJECT_PROGRESS_CHECKPOINT)
    parser.add_argument("--memory-fraction", type=float, default=0.235)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--poll-seconds", type=float, default=0.05)
    args = parser.parse_args()
    if args.native_checkpoint is None:
        parser.error("--native-checkpoint or PI05_LIBERO_CHECKPOINT is required")
    if args.object_progress_checkpoint is None:
        parser.error("--object-progress-checkpoint or OBJECT_PROGRESS_CHECKPOINT is required")
    if args.repeats < 2:
        parser.error("--repeats must be at least 2 to separate compile and steady-state calls")
    if args.arm == "all":
        result = _run_parent(args)
    else:
        if args.output is None:
            parser.error("--output is required for a child arm")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        result = _run_child(args)
    print(json.dumps({"status": result["status"], "output_dir": str(args.output_dir)}, sort_keys=True))
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
