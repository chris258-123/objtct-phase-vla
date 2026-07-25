"""Extract frozen pi0.5 visual and task-language features in dataset row order."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import hashlib
import json
from pathlib import Path

import flax.nnx as nnx
import h5py
import jax
import jax.numpy as jnp
import numpy as np
from object_progress_orientation import OPENPI_VIEW_NAMES
from object_progress_orientation import SOURCE_VIEW_NAMES
from object_progress_orientation import VIEW_MAPPING
from object_progress_orientation import flip_rgb
from object_progress_orientation import orientation_fields

from openpi.models import model as model_lib
from openpi.models import tokenizer as tokenizer_lib
from openpi.shared import image_tools
from openpi.training import config as config_lib
from openpi.training.progress_sidecar import file_sha256

VIEWS = SOURCE_VIEW_NAMES
PROGRESS_FIELDS = {
    "manifest_sha256",
    "selection_sha256",
    "completed_episodes",
    "completed_rows",
    "total_episodes",
    "total_rows",
    "checkpoint_params_sha256",
}


@nnx.jit
def embed_images(model, images):
    tokens, _ = model.PaliGemma.img(images, train=False)
    return jnp.mean(tokens, axis=1)


@nnx.jit
def embed_language(model, token_ids):
    return model.PaliGemma.llm(token_ids, method="embed")


def preprocess_images(images: np.ndarray) -> jax.Array:
    resized = image_tools.resize_with_pad(jnp.asarray(images), 224, 224)
    return resized.astype(jnp.float32) / 127.5 - 1.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--proprio-dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def load_model(checkpoint: Path):
    config = config_lib.get_config("pi05_libero")
    params = model_lib.restore_params(checkpoint / "params")
    return config.model.load(params), config.model.max_token_len


def write_json_atomic(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def checkpoint_params_fingerprint(checkpoint: Path) -> str:
    """Hash the deterministic relative-file/content inventory under params."""
    params_dir = (checkpoint / "params").expanduser().resolve()
    if not params_dir.is_dir():
        raise ValueError(f"pi0.5 checkpoint params directory is missing: {params_dir}")
    files = sorted(path for path in params_dir.rglob("*") if path.is_file())
    if not files:
        raise ValueError(f"pi0.5 checkpoint params directory is empty: {params_dir}")
    digest = hashlib.sha256()
    for path in files:
        relative = path.relative_to(params_dir).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(path.stat().st_size.to_bytes(16, "big"))
        digest.update(bytes.fromhex(file_sha256(path)))
    return digest.hexdigest()


def validate_resume_progress(
    progress: object,
    *,
    manifest_sha256: str,
    selection_sha256: str,
    episode_offsets: Sequence[int],
    checkpoint_params_sha256: str,
) -> int:
    if not isinstance(progress, dict) or set(progress) != PROGRESS_FIELDS:
        raise ValueError("Resume progress violates the exact feature-progress schema")
    if progress["manifest_sha256"] != manifest_sha256:
        raise ValueError("Resume manifest fingerprint differs")
    if progress["selection_sha256"] != selection_sha256:
        raise ValueError("Resume episode selection differs")
    if progress["checkpoint_params_sha256"] != checkpoint_params_sha256:
        raise ValueError("Resume pi0.5 checkpoint params fingerprint differs")
    total_episodes = len(episode_offsets) - 1
    total_rows = episode_offsets[-1]
    for field in ("completed_episodes", "completed_rows", "total_episodes", "total_rows"):
        value = progress[field]
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"Resume progress {field} must be a non-negative integer")
    if progress["total_episodes"] != total_episodes:
        raise ValueError("Resume progress total_episodes differs from selected episode offsets")
    if progress["total_rows"] != total_rows:
        raise ValueError("Resume progress total_rows differs from selected episode offsets")
    completed_episodes = progress["completed_episodes"]
    if completed_episodes > total_episodes:
        raise ValueError("Resume progress completed_episodes exceeds total_episodes")
    expected_rows = episode_offsets[completed_episodes]
    if progress["completed_rows"] != expected_rows:
        raise ValueError("Resume progress completed_rows is not the completed episode offset")
    return completed_episodes


def validate_resume_summary(summary: object, *, checkpoint_params_sha256: str) -> None:
    if not isinstance(summary, dict) or summary.get("checkpoint_params_sha256") != checkpoint_params_sha256:
        raise ValueError("Resume feature summary has a different pi0.5 checkpoint params fingerprint")


def flush_features_and_write_progress(features: np.ndarray, path: Path, payload: dict) -> None:
    features.flush()
    write_json_atomic(path, payload)


def publish_feature_summary(
    path: Path,
    summary: dict,
    *,
    visual_features_path: Path,
    language_features_path: Path,
) -> None:
    status = "PASS" if summary["visual_finite"] and summary["language_finite"] else "FAIL"
    report = {
        **summary,
        "status": status,
        "visual_features_sha256": file_sha256(visual_features_path),
        "language_features_sha256": file_sha256(language_features_path),
    }
    write_json_atomic(path, report)
    print(json.dumps(report, indent=2), flush=True)
    if status != "PASS":
        raise SystemExit(1)


def memmap_stats(array: np.ndarray, chunk_size: int = 4096) -> tuple[bool, float, float]:
    finite = True
    total = 0.0
    square_total = 0.0
    count = 0
    for start in range(0, len(array), chunk_size):
        chunk = np.asarray(array[start : start + chunk_size], dtype=np.float32)
        finite = finite and bool(np.isfinite(chunk).all())
        total += float(chunk.sum(dtype=np.float64))
        square_total += float(np.square(chunk, dtype=np.float32).sum(dtype=np.float64))
        count += chunk.size
    mean = total / count
    variance = max(0.0, square_total / count - mean * mean)
    return finite, mean, variance**0.5


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "feature_summary.json"
    feature_path = output_dir / "visual_features.float16.npy"
    progress_path = output_dir / "feature_progress.json"
    resume_existing = args.resume and feature_path.is_file() and progress_path.is_file()
    previous_summary = None
    if resume_existing:
        previous_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    write_json_atomic(summary_path, {"status": "IN_PROGRESS"})
    if not resume_existing:
        write_json_atomic(progress_path, {"completed_episodes": 0, "completed_rows": 0})

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    proprio = np.load(args.proprio_dataset, allow_pickle=False)
    episode_names = proprio["episode_names"].tolist()
    episode_indices = proprio["episode_indices"]
    task_names = proprio["task_names"].tolist()
    if str(proprio["manifest_sha256"]) != manifest["manifest_sha256"]:
        raise ValueError("Proprio dataset and manifest fingerprints differ")

    by_episode = {item["episode"]: item for item in manifest["items"] if item["training_eligible"]}
    selected_names = episode_names[: args.max_episodes] if args.max_episodes else episode_names
    selection_sha256 = hashlib.sha256("\n".join(selected_names).encode()).hexdigest()
    episode_offsets = [0]
    for name in selected_names:
        episode_offsets.append(episode_offsets[-1] + by_episode[name]["num_frames"])
    selected_rows = episode_offsets[-1]
    checkpoint_params_sha256 = checkpoint_params_fingerprint(args.checkpoint)
    if resume_existing:
        validate_resume_summary(previous_summary, checkpoint_params_sha256=checkpoint_params_sha256)
    write_json_atomic(
        summary_path,
        {
            "status": "IN_PROGRESS",
            "manifest_sha256": manifest["manifest_sha256"],
            "selection_sha256": selection_sha256,
            "episodes": len(selected_names),
            "rows": selected_rows,
            "checkpoint_params_sha256": checkpoint_params_sha256,
        },
    )

    completed_episodes = 0
    if resume_existing:
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        completed_episodes = validate_resume_progress(
            progress,
            manifest_sha256=manifest["manifest_sha256"],
            selection_sha256=selection_sha256,
            episode_offsets=episode_offsets,
            checkpoint_params_sha256=checkpoint_params_sha256,
        )
        features = np.load(feature_path, mmap_mode="r+")
        if features.shape != (selected_rows, len(VIEWS), 2048) or features.dtype != np.float16:
            raise ValueError(f"Resume feature file has unexpected shape or dtype: {features.shape}, {features.dtype}")
    if not resume_existing:
        features = np.lib.format.open_memmap(
            feature_path,
            mode="w+",
            dtype=np.float16,
            shape=(selected_rows, len(VIEWS), 2048),
        )
        flush_features_and_write_progress(
            features,
            progress_path,
            {
                "manifest_sha256": manifest["manifest_sha256"],
                "selection_sha256": selection_sha256,
                "completed_episodes": 0,
                "completed_rows": 0,
                "total_episodes": len(selected_names),
                "total_rows": selected_rows,
                "checkpoint_params_sha256": checkpoint_params_sha256,
            },
        )
    model, max_token_len = load_model(args.checkpoint)

    group_start = completed_episodes
    while group_start < len(selected_names):
        hdf5_path = by_episode[selected_names[group_start]]["hdf5_path"]
        group_end = group_start + 1
        while group_end < len(selected_names) and by_episode[selected_names[group_end]]["hdf5_path"] == hdf5_path:
            group_end += 1

        with h5py.File(hdf5_path, "r") as handle:
            for view_index, view in enumerate(VIEWS):
                pending_images = []
                pending_targets = []
                pending_count = 0

                def flush_pending(view_index=view_index) -> None:
                    nonlocal pending_images, pending_targets, pending_count
                    if not pending_images:
                        return
                    image_batch = flip_rgb(np.concatenate(pending_images, axis=0))
                    pooled = np.asarray(embed_images(model, preprocess_images(image_batch)), dtype=np.float16)
                    if pooled.shape != (pending_count, 2048):
                        raise ValueError(f"Unexpected pooled feature shape: {pooled.shape}")
                    source_start = 0
                    for target_start, target_count in pending_targets:
                        features[target_start : target_start + target_count, view_index] = pooled[
                            source_start : source_start + target_count
                        ]
                        source_start += target_count
                    pending_images = []
                    pending_targets = []
                    pending_count = 0

                for episode_ordinal in range(group_start, group_end):
                    episode = selected_names[episode_ordinal]
                    item = by_episode[episode]
                    length = item["num_frames"]
                    output_start = episode_offsets[episode_ordinal]
                    expected_rows = np.flatnonzero(episode_indices == episode_ordinal)
                    if len(expected_rows) != length or expected_rows[0] != output_start:
                        raise ValueError(f"Dataset row alignment failed for {episode}")
                    obs = handle["data"][item["demo_key"]]["obs"]
                    frame_start = 0
                    while frame_start < length:
                        capacity = args.batch_size - pending_count
                        take = min(capacity, length - frame_start)
                        pending_images.append(np.asarray(obs[view][frame_start : frame_start + take], dtype=np.uint8))
                        pending_targets.append((output_start + frame_start, take))
                        pending_count += take
                        frame_start += take
                        if pending_count == args.batch_size:
                            flush_pending()
                flush_pending()

        cursor = episode_offsets[group_end]
        flush_features_and_write_progress(
            features,
            progress_path,
            {
                "manifest_sha256": manifest["manifest_sha256"],
                "selection_sha256": selection_sha256,
                "completed_episodes": group_end,
                "completed_rows": cursor,
                "total_episodes": len(selected_names),
                "total_rows": selected_rows,
                "checkpoint_params_sha256": checkpoint_params_sha256,
            },
        )
        print(f"episodes={group_end}/{len(selected_names)} rows={cursor}/{selected_rows}", flush=True)
        group_start = group_end

    tokenizer = tokenizer_lib.PaligemmaTokenizer(max_len=max_token_len)
    language_features = np.zeros((len(task_names), 2048), dtype=np.float16)
    for index, combined_name in enumerate(task_names):
        task_name = combined_name.split("::", 1)[1]
        token_ids, token_mask = tokenizer.tokenize(task_name, state=None)
        embeddings = np.asarray(embed_language(model, jnp.asarray(token_ids[None], dtype=jnp.int32)))[0]
        mask = token_mask.astype(np.float32)[:, None]
        language_features[index] = ((embeddings * mask).sum(axis=0) / mask.sum()).astype(np.float16)
    language_path = output_dir / "language_features.float16.npy"
    np.save(language_path, language_features, allow_pickle=False)

    visual_finite, visual_mean, visual_std = memmap_stats(features)
    language_finite = bool(np.isfinite(language_features).all())

    summary = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_params_sha256": checkpoint_params_sha256,
        "manifest_sha256": manifest["manifest_sha256"],
        "episodes": len(selected_names),
        "rows": selected_rows,
        "views": list(VIEWS),
        "openpi_views": list(OPENPI_VIEW_NAMES),
        "view_mapping": VIEW_MAPPING,
        "visual_shape": list(features.shape),
        "visual_dtype": str(features.dtype),
        "visual_finite": visual_finite,
        "visual_mean": visual_mean,
        "visual_std": visual_std,
        "language_shape": list(language_features.shape),
        "language_finite": language_finite,
    }
    summary.update(orientation_fields())
    publish_feature_summary(
        summary_path,
        summary,
        visual_features_path=feature_path,
        language_features_path=language_path,
    )


if __name__ == "__main__":
    main()
