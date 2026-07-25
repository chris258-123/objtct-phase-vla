#!/usr/bin/env python3
"""Expand an authenticated owner-approved release for perception training."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any

from openpi.training.progress_sidecar import file_sha256
from openpi.training.progress_sidecar import load_approved_progress_manifest

FORMAT_VERSION = "owner_approved_progress_training_manifest_v1"
SPLIT_SEED = 20_260_725
PHASES = ("approach", "engage", "manipulate", "complete")


def _split_group(episodes: list[str], seed: int) -> dict[str, str]:
    ordered = sorted(episodes, key=lambda episode: hashlib.sha256(f"{seed}:{episode}".encode()).hexdigest())
    count = len(ordered)
    if count < 3:
        raise ValueError(f"Need at least three episodes per task, got {count}")
    validation = max(1, round(count * 0.1))
    test = max(1, round(count * 0.1))
    if validation + test >= count:
        raise ValueError(f"Task group is too small to split: {count}")
    result = dict.fromkeys(ordered[: count - validation - test], "train")
    result.update(dict.fromkeys(ordered[count - validation - test : count - test], "val"))
    result.update(dict.fromkeys(ordered[count - test :], "test"))
    return result


def _read_annotation(path: Path, item: dict[str, Any]) -> dict[str, Any]:
    annotation = json.loads(path.read_text(encoding="utf-8"))
    source = annotation.get("source")
    labels = annotation.get("frame_labels")
    if not isinstance(source, dict) or not isinstance(labels, dict):
        raise ValueError(f"Approved annotation is missing source labels: {path}")
    task_name = annotation.get("task_name")
    episode_id = item.get("episode_id")
    num_frames = source.get("num_frames")
    hdf5_path = source.get("hdf5_path")
    demo_key = source.get("demo_key")
    fps = source.get("fps")
    phases = labels.get("phases")
    uncertainty = labels.get("uncertainty_mask")
    provenance = annotation.get("provenance")
    if (
        not isinstance(task_name, str)
        or not task_name
        or annotation.get("episode_id") != episode_id
        or not isinstance(num_frames, int)
        or num_frames <= 0
        or not isinstance(hdf5_path, str)
        or not Path(hdf5_path).is_file()
        or not isinstance(demo_key, str)
        or not demo_key
        or not isinstance(fps, int | float)
        or isinstance(fps, bool)
        or fps <= 0
        or not isinstance(phases, list)
        or not isinstance(uncertainty, list)
        or len(phases) != num_frames
        or len(uncertainty) != num_frames
        or any(phase not in PHASES for phase in phases)
        or any(not isinstance(value, bool) for value in uncertainty)
        or not isinstance(provenance, dict)
    ):
        raise ValueError(f"Approved annotation cannot supply perception metadata: {path}")
    return {
        "task_name": task_name,
        "hdf5_path": str(Path(hdf5_path).resolve()),
        "demo_key": demo_key,
        "fps": float(fps),
        "num_frames": num_frames,
        "uncertain_frames": int(sum(uncertainty)),
        "phase_counts": dict(Counter(phases)),
        "annotation_provenance": provenance,
    }


def build_owner_approved_training_manifest(
    *, approved_manifest_path: Path, output_path: Path, split_seed: int = SPLIT_SEED
) -> dict[str, Any]:
    """Materialize metadata from the immutable 1443-episode approval release.

    ``manifest_sha256`` is a semantic fingerprint of approved episode identity,
    deterministic query split, and annotation hashes. Perception assets bind to
    it, while ``approved_manifest_sha256`` preserves the raw release file hash
    and progress sidecars bind to the derived manifest file hash.
    """

    approved_manifest_path = approved_manifest_path.expanduser().resolve()
    output_path = output_path.expanduser().resolve()
    if output_path.exists():
        raise FileExistsError(f"Refusing to replace training manifest: {output_path}")
    approved, episodes = load_approved_progress_manifest(approved_manifest_path)
    approved_sha256 = file_sha256(approved_manifest_path)
    items: list[dict[str, Any]] = []
    for source_item in episodes:
        suite = source_item["suite"]
        episode_id = source_item["episode_id"]
        annotation_path = Path(source_item["annotation"]).expanduser().resolve()
        metadata = _read_annotation(annotation_path, source_item)
        item = dict(source_item)
        item.update(
            {
                "episode": f"{suite}/{episode_id:04d}",
                "annotation_path": str(annotation_path),
                "hdf5_path": metadata["hdf5_path"],
                "demo_key": metadata["demo_key"],
                "fps": metadata["fps"],
                "task_name": metadata["task_name"],
                "num_frames": metadata["num_frames"],
                "uncertain_frames": metadata["uncertain_frames"],
                "phase_counts": metadata["phase_counts"],
                "annotation_provenance": metadata["annotation_provenance"],
                "action_training_eligible": True,
                "source_partition": "owner_approved_1443",
            }
        )
        items.append(item)

    task_episodes: dict[tuple[str, str], list[str]] = {}
    for item in items:
        task_episodes.setdefault((item["suite"], item["task_name"]), []).append(item["episode"])
    splits: dict[str, str] = {}
    for episodes_for_task in task_episodes.values():
        splits.update(_split_group(episodes_for_task, split_seed))
    for item in items:
        item["split"] = splits[item["episode"]]

    split_counts = Counter(item["split"] for item in items)
    frame_counts = Counter({"train": 0, "val": 0, "test": 0})
    certain_frame_counts = Counter({"train": 0, "val": 0, "test": 0})
    phase_counts = Counter()
    for item in items:
        split = item["split"]
        frame_counts[split] += item["num_frames"]
        certain_frame_counts[split] += item["num_frames"] - item["uncertain_frames"]
        phase_counts.update(item["phase_counts"])
    fingerprint = hashlib.sha256(
        "\n".join(
            f"{item['episode']}\t{item['split']}\t{item['annotation_sha256']}"
            for item in items
        ).encode()
    ).hexdigest()
    manifest = {
        "format_version": FORMAT_VERSION,
        "release_id": approved["release_id"],
        "scope": approved["scope"],
        "pipeline_version": "owner_approved_progress_training_manifest_v1",
        "approved_manifest": str(approved_manifest_path),
        "approved_manifest_sha256": approved_sha256,
        "source_base_manifest": approved["source_base_manifest"],
        "source_base_manifest_sha256": approved["source_base_manifest_sha256"],
        "annotation_approval_report": approved["annotation_approval_report"],
        "annotation_approval_report_sha256": approved["annotation_approval_report_sha256"],
        "annotation_release": approved["annotation_release"],
        "manifest_sha256": fingerprint,
        "split_seed": split_seed,
        "split_protocol": "episode-level 80/10/10 within each suite/task group",
        "total": len(items),
        "training_eligible": len(items),
        "excluded": 0,
        "unresolved_review": 0,
        "quality_counts": {"accepted": len(items), "excluded": 0},
        "counts": {
            "splits": dict(split_counts),
            "frames": dict(frame_counts),
            "certain_frames": dict(certain_frame_counts),
            "phases": dict(phase_counts),
            "task_groups": len(task_episodes),
        },
        "items": items,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approved-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split-seed", type=int, default=SPLIT_SEED)
    args = parser.parse_args()
    manifest = build_owner_approved_training_manifest(
        approved_manifest_path=args.approved_manifest,
        output_path=args.output,
        split_seed=args.split_seed,
    )
    print(json.dumps({"output": str(args.output), **manifest["counts"]}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
