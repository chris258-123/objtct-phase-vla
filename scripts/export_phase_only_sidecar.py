"""Export Phase-only action-control sidecars from frozen Phase predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(4 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def sample_ids(manifest: dict, proprio: np.lib.npyio.NpzFile) -> list[str]:
    items = {item["episode"]: item for item in manifest["items"] if item["training_eligible"]}
    names = [str(value) for value in proprio["episode_names"]]
    return [
        f"{items[names[int(ep)]]['suite']}/{items[names[int(ep)]]['task_name']}/"
        f"{items[names[int(ep)]]['demo_key']}/{int(frame)}"
        for ep, frame in zip(proprio["episode_indices"], proprio["frame_indices"])
    ]


def split_safe_shuffle(values: np.ndarray, split_ids: np.ndarray) -> np.ndarray:
    result = values.copy()
    for split in np.unique(split_ids):
        rows = np.flatnonzero(split_ids == split)
        if len(rows) > 1:
            # Stable hash order gives a reproducible derangement without
            # mixing frozen train/validation/test distributions.
            order = sorted(rows.tolist(), key=lambda row: hashlib.sha256(f"phase-only/{split}/{row}".encode()).digest())
            result[rows] = values[np.asarray(order[1:] + order[:1], dtype=np.int64)]
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--proprio-dataset", type=Path, required=True)
    parser.add_argument("--phase-probabilities", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("oracle", "predicted", "uniform", "zero", "shuffled"), required=True)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    proprio = np.load(args.proprio_dataset, allow_pickle=False)
    phase_artifact = np.load(args.phase_probabilities, allow_pickle=False)
    probabilities = np.asarray(phase_artifact["probabilities"], dtype=np.float32)
    labels = np.asarray(proprio["labels"], dtype=np.int64)
    split_ids = np.asarray(proprio["split_ids"], dtype=np.uint8)
    rows = len(labels)
    if probabilities.shape != (rows, 4) or split_ids.shape != (rows,):
        raise ValueError(f"phase/proprio shape mismatch: probabilities={probabilities.shape}, rows={rows}")
    if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1.0, atol=2e-3):
        raise ValueError("Phase probabilities must be finite and normalized")
    if args.mode == "oracle":
        phase = np.eye(4, dtype=np.float32)[labels]
    elif args.mode == "predicted":
        phase = probabilities
    elif args.mode == "uniform":
        phase = np.full((rows, 4), 0.25, dtype=np.float32)
    elif args.mode == "zero":
        phase = np.zeros((rows, 4), dtype=np.float32)
    else:
        phase = split_safe_shuffle(probabilities, split_ids)
    ids = sample_ids(manifest, proprio)
    if len(ids) != len(set(ids)):
        raise ValueError("Phase-only sample IDs are not unique")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.output_dir / "phase_probabilities.float16.npy", phase.astype(np.float16), allow_pickle=False)
    np.save(args.output_dir / "split_ids.uint8.npy", split_ids, allow_pickle=False)
    (args.output_dir / "sample_ids.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    forbidden = [p.name for p in args.output_dir.iterdir() if p.name != "report.json" and any(
        token in p.name.lower() for token in ("proposal", "visual_slot", "geometry", "router", "track", "object")
    )]
    report = {
        "status": "PASS" if not forbidden else "FAIL",
        "format_version": "phase_only_sidecar_v1",
        "mode": args.mode,
        "rows": rows,
        "phase_shape": list(phase.shape),
        "phase_dtype": "float16",
        "phase_normalized": bool(np.allclose(phase.sum(axis=1), 1.0, atol=2e-3)),
        "phase_all_zero": bool(np.all(phase == 0.0)),
        "finite": bool(np.isfinite(phase).all()),
        "sample_id_count": len(ids),
        "sample_id_unique": len(ids) == len(set(ids)),
        "split_id_counts": {str(i): int(np.sum(split_ids == i)) for i in (0, 1, 2)},
        "sample_ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
        "phase_probability_sha256": sha256_file(args.output_dir / "phase_probabilities.float16.npy"),
        "split_ids_sha256": sha256_file(args.output_dir / "split_ids.uint8.npy"),
        "source_phase_sha256": sha256_file(args.phase_probabilities),
        "forbidden_files": forbidden,
        "ground_truth_object_inputs": False,
        "object_name_inputs": False,
        "proposal_inputs": False,
        "tracked_memory_inputs": False,
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
