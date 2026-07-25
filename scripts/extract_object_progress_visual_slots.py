"""Extract frozen SigLIP features for independent learned RGB proposals."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path

import flax.nnx as nnx
import flax.nnx.bridge as nnx_bridge
import h5py
import jax.numpy as jnp
import numpy as np
from object_progress_orientation import OPENPI_VIEW_NAMES
from object_progress_orientation import SOURCE_VIEW_NAMES
from object_progress_orientation import VIEW_MAPPING
from object_progress_orientation import flip_rgb
from object_progress_orientation import orientation_fields
from object_progress_visual_slot_ops import FEATURE_DIM
from object_progress_visual_slot_ops import GRID_SIZE
from object_progress_visual_slot_ops import MAX_PROPOSALS
from object_progress_visual_slot_ops import pool_proposals

from openpi.models import model as model_lib
import openpi.models.gemma as gemma_lib
import openpi.models.siglip as siglip_lib
from openpi.shared import image_tools
from openpi.training import config as config_lib


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def create_image_tower():
    config = config_lib.get_config("pi05_libero")
    paligemma = gemma_lib.get_config(config.model.paligemma_variant)
    image_tower = nnx_bridge.ToNNX(
        siglip_lib.Module(
            num_classes=paligemma.width,
            variant="So400m/14",
            pool_type="none",
            scan=True,
            dtype_mm=config.model.dtype,
        )
    )
    image_tower.lazy_init(jnp.zeros((1, 224, 224, 3), dtype=jnp.float32), train=False, rngs=nnx.Rngs(0))
    return image_tower


def load_image_tower(checkpoint: Path):
    params = model_lib.restore_params(checkpoint / "params", restore_type=np.ndarray, dtype=jnp.bfloat16)
    image_params = params["PaliGemma"]["img"]
    del params
    gc.collect()
    abstract_tower = nnx.eval_shape(create_image_tower)
    graphdef, state = nnx.split(abstract_tower)
    state.replace_by_pure_dict(image_params)
    return nnx.merge(graphdef, state)


@nnx.jit
def embed_patch_tokens(image_tower, images):
    resized = image_tools.resize_with_pad(images, 224, 224)
    normalized = resized.astype(jnp.float32) / 127.5 - 1.0
    tokens, _ = image_tower(normalized, train=False)
    return tokens


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    for name in ("manifest", "proprio_dataset", "proposal_dataset", "checkpoint", "output_dir"):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    proprio = np.load(args.proprio_dataset, allow_pickle=False)
    proposals = np.load(args.proposal_dataset, allow_pickle=False)
    expected = str(proprio["manifest_sha256"])
    if manifest["manifest_sha256"] != expected or str(proposals["manifest_sha256"]) != expected:
        raise ValueError("Manifest hashes differ")
    if not np.array_equal(proposals["rows"], np.arange(len(proprio["labels"]))):
        raise ValueError("Proposal rows do not cover the frozen row order")
    geometry = proposals["geometry"]
    proposal_mask = proposals["proposal_mask"]
    if (
        str(proposals["orientation"]) != "training_horizontal_flip"
        or bool(proposals["future_frame_inputs"])
        or json.loads(str(proposals["flip_contract_json"])) != orientation_fields()["flip_contract"]
        or tuple(json.loads(str(proposals["source_views_json"]))) != tuple(SOURCE_VIEW_NAMES)
        or tuple(json.loads(str(proposals["openpi_views_json"]))) != tuple(OPENPI_VIEW_NAMES)
        or json.loads(str(proposals["view_mapping_json"])) != VIEW_MAPPING
    ):
        raise ValueError("Proposal dataset violates the canonical orientation contract")
    if geometry.shape != (len(proprio["labels"]), MAX_PROPOSALS, 8):
        raise ValueError(f"Unexpected proposal geometry shape {geometry.shape}")

    items = {item["episode"]: item for item in manifest["items"] if item["training_eligible"]}
    episode_names = [str(value) for value in proprio["episode_names"]]
    selected_names = episode_names[: args.max_episodes] if args.max_episodes else episode_names
    episode_indices = proprio["episode_indices"]
    selected_rows = int(sum((episode_indices == index).sum() for index in range(len(selected_names))))
    proposal_sha = sha256_file(args.proposal_dataset)
    selection_sha = hashlib.sha256("\n".join(selected_names).encode()).hexdigest()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    feature_path = args.output_dir / "learned_visual_slots.float16.npy"
    progress_path = args.output_dir / "progress.json"
    completed = 0
    if args.resume and feature_path.is_file() and progress_path.is_file():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if (
            progress["manifest_sha256"] != expected
            or progress["proposal_dataset_sha256"] != proposal_sha
            or progress["selection_sha256"] != selection_sha
        ):
            raise ValueError("Resume fingerprint differs")
        completed = int(progress["completed_episodes"])
        features = np.load(feature_path, mmap_mode="r+")
        if features.shape != (selected_rows, MAX_PROPOSALS, FEATURE_DIM) or features.dtype != np.float16:
            raise ValueError("Resume feature array differs")
    else:
        features = np.lib.format.open_memmap(
            feature_path,
            mode="w+",
            dtype=np.float16,
            shape=(selected_rows, MAX_PROPOSALS, FEATURE_DIM),
        )

    image_tower = load_image_tower(args.checkpoint)
    for episode_index in range(completed, len(selected_names)):
        episode_name = selected_names[episode_index]
        rows = np.flatnonzero(episode_indices == episode_index)
        if not len(rows) or rows[-1] >= selected_rows:
            raise ValueError(f"Row alignment failed for {episode_name}")
        item = items[episode_name]
        with h5py.File(item["hdf5_path"], "r") as handle:
            images = handle["data"][item["demo_key"]]["obs"]["agentview_rgb"]
            for start in range(0, len(rows), args.batch_size):
                stop = min(len(rows), start + args.batch_size)
                batch_rows = rows[start:stop]
                tokens = np.asarray(
                    embed_patch_tokens(
                        image_tower, jnp.asarray(flip_rgb(np.asarray(images[start:stop], dtype=np.uint8)))
                    )
                )
                pooled = pool_proposals(
                    tokens,
                    np.asarray(geometry[batch_rows], dtype=np.float32),
                    proposal_mask[batch_rows],
                )
                features[batch_rows] = pooled.astype(np.float16)
        features.flush()
        write_json_atomic(
            progress_path,
            {
                "completed_episodes": episode_index + 1,
                "completed_rows": int(rows[-1] + 1),
                "manifest_sha256": expected,
                "proposal_dataset_sha256": proposal_sha,
                "selection_sha256": selection_sha,
                "total_episodes": len(selected_names),
                "total_rows": selected_rows,
            },
        )
        print(f"episodes={episode_index + 1}/{len(selected_names)} rows={rows[-1] + 1}/{selected_rows}", flush=True)

    finite = True
    padding_zero = True
    for start in range(0, selected_rows, 256):
        stop = min(selected_rows, start + 256)
        block = np.asarray(features[start:stop])
        finite &= bool(np.isfinite(block).all())
        padding_zero &= bool(np.all(block[~proposal_mask[start:stop]] == 0))
    report = {
        **orientation_fields(),
        "status": "PASS" if finite and padding_zero else "FAIL",
        "manifest_sha256": expected,
        "proposal_dataset_sha256": proposal_sha,
        "checkpoint": str(args.checkpoint),
        "episodes": len(selected_names),
        "rows": selected_rows,
        "view": SOURCE_VIEW_NAMES[0],
        "openpi_view": OPENPI_VIEW_NAMES[0],
        "view_mapping": VIEW_MAPPING,
        "patch_grid": [GRID_SIZE, GRID_SIZE],
        "feature_shape": list(features.shape),
        "feature_dtype": str(features.dtype),
        "finite": finite,
        "padding_zero": padding_zero,
        "causal_carry": False,
        "tracking_features": False,
        "object_names_in_feature_file": False,
        "visual_slots_sha256": sha256_file(feature_path),
    }
    write_json_atomic(args.output_dir / "report.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
