"""Project 2048-D learned visual slots to fixed 64-D tracking features."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from tracking_ops import TRACKING_DIM
from tracking_ops import project_features


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(4 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def write_json_atomic(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--visual-slots", type=Path, required=True)
    parser.add_argument("--visual-report", type=Path, required=True)
    parser.add_argument("--proposal-dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--chunk-rows", type=int, default=256)
    args = parser.parse_args()
    report = json.loads(args.visual_report.read_text(encoding="utf-8"))
    proposals = np.load(args.proposal_dataset, allow_pickle=False)
    features = np.load(args.visual_slots, mmap_mode="r")
    proposal_mask = proposals["proposal_mask"]
    if tuple(features.shape[:2]) != proposal_mask.shape or features.shape[-1] != 2048:
        raise ValueError("Visual/proposal shape mismatch")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "tracking_features.float16.npy"
    output = np.lib.format.open_memmap(
        output_path, mode="w+", dtype=np.float16, shape=(*proposal_mask.shape, TRACKING_DIM)
    )
    for start in range(0, len(features), args.chunk_rows):
        stop = min(len(features), start + args.chunk_rows)
        output[start:stop] = project_features(features[start:stop], proposal_mask[start:stop]).astype(np.float16)
        if stop % 4096 < args.chunk_rows:
            output.flush()
            print(f"rows={stop}/{len(features)}", flush=True)
    output.flush()
    finite = bool(np.isfinite(output).all())
    padding_zero = bool(np.all(output[~proposal_mask] == 0))
    payload = {
        "status": "PASS" if finite and padding_zero else "FAIL",
        "manifest_sha256": str(proposals["manifest_sha256"]),
        "source_visual_sha256": report["visual_slots_sha256"],
        "proposal_dataset_sha256": report["proposal_dataset_sha256"],
        "shape": list(output.shape),
        "dtype": str(output.dtype),
        "projection": "fixed_signed_group_v1",
        "projection_seed": 20260721,
        "finite": finite,
        "padding_zero": padding_zero,
        "object_name_inputs": False,
        "tracking_features_sha256": sha256_file(output_path),
    }
    write_json_atomic(args.output_dir / "report.json", payload)
    print(json.dumps(payload, indent=2), flush=True)
    if payload["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
