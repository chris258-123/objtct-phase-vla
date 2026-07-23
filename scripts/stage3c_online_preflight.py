"""Audit the online POR pipeline before any LIBERO rollout is allowed."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

from flax import traverse_util
import flax.nnx as nnx
import h5py
import jax
import jax.numpy as jnp
import numpy as np

from dry_run_por_stage3b import restore_adapter
from dry_run_por_stage3b import sha256_file
from dry_run_por_stage3b import sanitize
from openpi.models import model as model_lib
from openpi.models import pi0_config
from openpi.shared import image_tools
from run_por_stage3b_pilot import validation_loader


MAX_SLOTS = 16
HISTORY = 8
EXPECTED_SHA256 = {
    "phase": "95dd43a3a2230077dd7a5f17ccc019b9f2c180588f73b39ebccdb2984e0c356c",
    "detector": "a8b74f7ab690a7fcf294dfc91887f173324a6aab071bc8729460700dd3ed39d1",
    "router": "82b95b264ba816b3f7aec998f1244bf1cf0ed771cda1181728159bb2374df578",
    "adapter": "9c6add909e5fce5a9ac6e0b200e4542bcc97fb737a9a727dd2bb46961653eacb",
}


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def select_validation_ids(sample_ids: list[str], count: int = 8) -> list[str]:
    selected: list[str] = []
    used_tasks: set[str] = set()
    suite_counts: dict[str, int] = {}
    for sample_id in sample_ids:
        suite, task, _, frame = sample_id.split("/", 3)
        task_id = f"{suite}/{task}"
        if int(frame) < HISTORY - 1 or task_id in used_tasks or suite_counts.get(suite, 0) >= 2:
            continue
        selected.append(sample_id)
        used_tasks.add(task_id)
        suite_counts[suite] = suite_counts.get(suite, 0) + 1
        if len(selected) == count:
            break
    if len(selected) != count or len(suite_counts) != 4:
        raise ValueError(f"Could not select {count} validation rows across four suites: {suite_counts}")
    return selected


def normalized_images(images: np.ndarray) -> jax.Array:
    resized = image_tools.resize_with_pad(jnp.asarray(images), 224, 224)
    return resized.astype(jnp.float32) / 127.5 - 1.0


@nnx.jit
def embed_images(model, images):
    tokens, _ = model.PaliGemma.img(normalized_images(images), train=False)
    return tokens, jnp.mean(tokens, axis=1)


def padding_zero(values: np.ndarray, mask: np.ndarray) -> bool:
    return bool(np.all(values[~mask] == 0))


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in (
        "manifest",
        "proprio_dataset",
        "language_features",
        "phase_checkpoint",
        "detector_checkpoint",
        "router_checkpoint",
        "phase_code_dir",
        "proposal_code_dir",
        "sidecar",
        "validation_sample_ids",
        "base_checkpoint",
        "adapter_checkpoint",
        "torch_python",
        "torch_helper",
        "work_dir",
        "output",
    ):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(args.phase_code_dir))
    sys.path.insert(0, str(args.proposal_code_dir))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    proprio = np.load(args.proprio_dataset, allow_pickle=False)
    expected_manifest = str(proprio["manifest_sha256"])
    if manifest["manifest_sha256"] != expected_manifest:
        raise ValueError("Manifest and proprio fingerprints differ")
    input_hashes = {
        "phase": sha256_file(args.phase_checkpoint),
        "detector": sha256_file(args.detector_checkpoint),
        "router": sha256_file(args.router_checkpoint),
        "adapter": sha256_file(args.adapter_checkpoint),
    }
    if input_hashes != EXPECTED_SHA256:
        raise ValueError(f"Frozen checkpoint hashes differ: {input_hashes}")
    validation_ids = args.validation_sample_ids.read_text(encoding="utf-8").splitlines()
    selected_ids = select_validation_ids(validation_ids)

    sidecar_ids = (args.sidecar / "sample_ids.txt").read_text(encoding="utf-8").splitlines()
    index_by_id = {sample_id: index for index, sample_id in enumerate(sidecar_ids)}
    selected_rows = np.asarray([index_by_id[sample_id] for sample_id in selected_ids], dtype=np.int64)
    side_geometry = np.load(args.sidecar / "proposal_geometry.float16.npy", mmap_mode="r")
    side_mask = np.load(args.sidecar / "proposal_mask.bool.npy", mmap_mode="r")
    side_visual = np.load(args.sidecar / "visual_slots.float16.npy", mmap_mode="r")
    side_phase = np.load(args.sidecar / "phase_probabilities.float16.npy", mmap_mode="r")
    side_router = np.load(args.sidecar / "router_probabilities.float16.npy", mmap_mode="r")

    episode_names = [str(value) for value in proprio["episode_names"]]
    task_names = [str(value) for value in proprio["task_names"]]
    items = {item["episode"]: item for item in manifest["items"] if item["training_eligible"]}
    base_histories = []
    wrist_histories = []
    state_histories = []
    current_base = []
    for row in selected_rows:
        episode_index = int(proprio["episode_indices"][row])
        frame = int(proprio["frame_indices"][row])
        episode_start = int(row) - frame
        history_rows = np.maximum(episode_start, int(row) - np.arange(HISTORY - 1, -1, -1))
        state_histories.append(np.asarray(proprio["full_proprio"][history_rows], dtype=np.float32))
        item = items[episode_names[episode_index]]
        frames = np.maximum(0, frame - np.arange(HISTORY - 1, -1, -1))
        with h5py.File(item["hdf5_path"], "r") as handle:
            obs = handle["data"][item["demo_key"]]["obs"]
            base = np.asarray(obs["agentview_rgb"][frames], dtype=np.uint8)
            wrist = np.asarray(obs["eye_in_hand_rgb"][frames], dtype=np.uint8)
        base_histories.append(base)
        wrist_histories.append(wrist)
        current_base.append(base[-1])
    base_histories = np.stack(base_histories)
    wrist_histories = np.stack(wrist_histories)
    state_histories = np.stack(state_histories)
    current_base = np.stack(current_base)

    model_config = pi0_config.Pi0Config(
        pi05=True,
        action_horizon=10,
        discrete_state_input=False,
        train_spatial_augmentation=False,
        por=True,
    )
    base_params = model_lib.restore_params(args.base_checkpoint, dtype=jnp.bfloat16)
    model = model_config.load(base_params, allow_missing_optional_adapter_params=True)
    trainable_filter = nnx.All(nnx.Param, nnx.Not(model_config.get_freeze_filter()))
    adapter_contract = restore_adapter(model, args.adapter_checkpoint, trainable_filter)

    image_start = time.perf_counter()
    flat_base = base_histories.reshape(-1, *base_histories.shape[-3:])
    flat_wrist = wrist_histories.reshape(-1, *wrist_histories.shape[-3:])
    current_tokens, base_pooled = embed_images(model, jnp.asarray(flat_base))
    _, wrist_pooled = embed_images(model, jnp.asarray(flat_wrist))
    jax.block_until_ready(wrist_pooled)
    visual_history = np.stack(
        (
            np.asarray(base_pooled).reshape(len(selected_rows), HISTORY, 2048),
            np.asarray(wrist_pooled).reshape(len(selected_rows), HISTORY, 2048),
        ),
        axis=2,
    ).astype(np.float16).astype(np.float32)
    patch_tokens = np.asarray(current_tokens).reshape(len(selected_rows), HISTORY, 256, 2048)[:, -1]
    image_seconds = time.perf_counter() - image_start

    task_indices = proprio["task_indices"][selected_rows].astype(np.int64)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    torch_input = args.work_dir / "torch_input.npz"
    torch_output = args.work_dir / "torch_output.npz"
    np.savez(
        torch_input,
        current_base=current_base,
        visual_history=visual_history,
        state_histories=state_histories,
        task_indices=task_indices,
        patch_tokens=patch_tokens.astype(np.float32),
    )
    torch_start = time.perf_counter()
    subprocess.run(
        [
            str(args.torch_python),
            str(args.torch_helper),
            "--input", str(torch_input),
            "--output", str(torch_output),
            "--language-features", str(args.language_features),
            "--phase-checkpoint", str(args.phase_checkpoint),
            "--detector-checkpoint", str(args.detector_checkpoint),
            "--router-checkpoint", str(args.router_checkpoint),
            "--phase-code-dir", str(args.phase_code_dir),
            "--proposal-code-dir", str(args.proposal_code_dir),
        ],
        check=True,
    )
    torch_seconds = time.perf_counter() - torch_start
    with np.load(torch_output, allow_pickle=False) as online:
        online_geometry = online["geometry"].astype(np.float32)
        online_mask = online["mask"].astype(bool)
        online_visual = online["visual"].astype(np.float32)
        online_phase = online["phase"].astype(np.float64)
        online_router = online["router"].astype(np.float32)
        detector_seconds = float(online["detector_seconds"])

    reference_geometry = np.asarray(side_geometry[selected_rows], dtype=np.float32)
    reference_mask = np.asarray(side_mask[selected_rows])
    reference_visual = np.asarray(side_visual[selected_rows], dtype=np.float32)
    reference_phase = np.asarray(side_phase[selected_rows], dtype=np.float32)
    reference_router = np.asarray(side_router[selected_rows], dtype=np.float32)
    valid = online_mask
    visual_left = online_visual[valid].astype(np.float64)
    visual_right = reference_visual[valid].astype(np.float64)
    cosine = np.sum(visual_left * visual_right, axis=1) / np.maximum(
        np.linalg.norm(visual_left, axis=1) * np.linalg.norm(visual_right, axis=1), 1e-12
    )
    consistency = {
        "mask_exact": bool(np.array_equal(online_mask, reference_mask)),
        "geometry_max_abs_error": float(np.max(np.abs(online_geometry - reference_geometry))),
        "visual_max_abs_error": float(np.max(np.abs(online_visual - reference_visual))),
        "visual_valid_cosine_mean": float(np.mean(cosine)),
        "phase_max_abs_error": float(np.max(np.abs(online_phase - reference_phase))),
        "phase_argmax_agreement": float(np.mean(online_phase.argmax(1) == reference_phase.argmax(1))),
        "router_probability_l1_mean": float(np.mean(np.sum(np.abs(online_router - reference_router), axis=1))),
        "router_top1_agreement": float(np.mean(online_router.argmax(1) == reference_router.argmax(1))),
    }

    action_id = selected_ids[0]
    loader = validation_loader(model_config, str(args.sidecar), [action_id], batch_size=1)
    raw_observation, _, metadata = next(iter(loader.iter_with_metadata()))
    if list(metadata.sample_ids) != [action_id]:
        raise ValueError("Action preflight loader returned a different sample")
    observation = sanitize(raw_observation).replace(
        por_visual_slots=jnp.asarray(online_visual[:1]),
        por_geometry=jnp.asarray(online_geometry[:1]),
        por_router_probabilities=jnp.asarray(online_router[:1]),
        por_phase_probabilities=jnp.asarray(online_phase[:1], dtype=jnp.float32),
        por_proposal_mask=jnp.asarray(online_mask[:1]),
    )
    fixed_noise = jax.random.normal(jax.random.key(20260724), (1, 10, 32))
    action_start = time.perf_counter()
    actions = model.sample_actions(jax.random.key(20260725), observation, num_steps=10, noise=fixed_noise)
    jax.block_until_ready(actions)
    first_action_seconds = time.perf_counter() - action_start
    permutation = np.arange(MAX_SLOTS)[::-1]
    permuted = observation.replace(
        por_visual_slots=observation.por_visual_slots[:, permutation],
        por_geometry=observation.por_geometry[:, permutation],
        por_router_probabilities=observation.por_router_probabilities[:, permutation],
        por_proposal_mask=observation.por_proposal_mask[:, permutation],
    )
    second_start = time.perf_counter()
    permuted_actions = model.sample_actions(jax.random.key(20260725), permuted, num_steps=10, noise=fixed_noise)
    jax.block_until_ready(permuted_actions)
    warm_action_seconds = time.perf_counter() - second_start
    action_permutation_error = float(np.max(np.abs(np.asarray(actions) - np.asarray(permuted_actions))))

    arrays = (online_geometry, online_visual, online_phase, online_router, np.asarray(actions))
    finite = all(bool(np.isfinite(values).all()) for values in arrays)
    router_sums = online_router.sum(axis=1)
    gates = {
        "selected_eight_validation_rows_four_suites": len(selected_ids) == 8,
        "online_arrays_finite": finite,
        "proposal_mask_exact": consistency["mask_exact"],
        "geometry_max_abs_le_2e_3": consistency["geometry_max_abs_error"] <= 2e-3,
        "visual_max_abs_le_3e_2": consistency["visual_max_abs_error"] <= 3e-2,
        "visual_cosine_ge_0_999": consistency["visual_valid_cosine_mean"] >= 0.999,
        "phase_argmax_exact": consistency["phase_argmax_agreement"] == 1.0,
        "phase_probability_max_abs_le_2e_2": consistency["phase_max_abs_error"] <= 2e-2,
        "router_top1_exact": consistency["router_top1_agreement"] == 1.0,
        "router_probability_l1_mean_le_2e_2": consistency["router_probability_l1_mean"] <= 2e-2,
        "padding_zero": padding_zero(online_geometry, online_mask)
        and padding_zero(online_visual, online_mask)
        and padding_zero(online_router, online_mask),
        "router_normalized_atol_2e_3": bool(np.allclose(router_sums, 1.0, atol=2e-3)),
        "action_shape_horizon_10": tuple(actions.shape) == (1, 10, 32),
        "action_slot_permutation_le_1e_5": action_permutation_error <= 1e-5,
    }
    report = {
        "status": "ONLINE_ROLLOUT_PREFLIGHT_PASSED" if all(gates.values()) else "ONLINE_ROLLOUT_PREFLIGHT_FAILED",
        "scope": "VALIDATION_ONLY_ONLINE_PIPELINE_NO_TEST_NO_ROLLOUT_NO_SUCCESS_RATE",
        "gates": gates,
        "selected_sample_ids": selected_ids,
        "selected_rows": selected_rows.tolist(),
        "consistency": consistency,
        "action": {
            "sample_id": action_id,
            "shape": list(actions.shape),
            "finite": bool(np.isfinite(np.asarray(actions)).all()),
            "slot_permutation_max_abs_error": action_permutation_error,
            "first_compile_and_infer_seconds": first_action_seconds,
            "warm_infer_seconds": warm_action_seconds,
        },
        "timing": {
            "image_embedding_seconds_for_eight": image_seconds,
            "detector_seconds_for_eight": detector_seconds,
            "torch_subprocess_total_seconds": torch_seconds,
        },
        "hashes": {
            "manifest_sha256": expected_manifest,
            "phase_checkpoint_sha256": input_hashes["phase"],
            "detector_checkpoint_sha256": input_hashes["detector"],
            "router_checkpoint_sha256": input_hashes["router"],
            "adapter_checkpoint_sha256": input_hashes["adapter"],
        },
        "adapter_parameter_contract": adapter_contract,
        "ground_truth_inputs": False,
        "object_name_inputs": False,
        "tracked_memory_inputs": False,
        "test_rows_read": 0,
        "rollouts_run": 0,
        "script_sha256": sha256_file(Path(__file__)),
    }
    write_json_atomic(args.output, report)
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    if report["status"] != "ONLINE_ROLLOUT_PREFLIGHT_PASSED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
