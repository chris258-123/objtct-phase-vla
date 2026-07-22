"""Reindex Phase inputs onto the formal LIBERO+ baseline manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from openpi.training.config import get_config
from openpi.training.libero_plus import LiberoPlusDataset
from openpi.training.libero_plus import _entry_sample_id


def sha256_bytes(values: bytes) -> str:
    return hashlib.sha256(values).hexdigest()


def official_ids(split: str) -> list[str]:
    config = get_config("pi05_libero_matched_flow")
    data = config.data.create(Path("/tmp/phase_moe_sidecar_assets"), config.model)
    dataset = LiberoPlusDataset(
        data.libero_plus_index,
        split_manifest=data.libero_plus_split_manifest,
        split=split,
        max_objects=data.libero_plus_max_objects,
    )
    return [_entry_sample_id(entry) for entry in dataset.entries]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("oracle", "predicted", "shuffled"), required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    source_report_path = args.source / "report.json"
    source_report = json.loads(source_report_path.read_text(encoding="utf-8"))
    if source_report.get("status") != "PASS" or source_report.get("mode") != args.mode:
        raise ValueError(
            f"Source sidecar report must be PASS mode={args.mode!r}, got "
            f"status={source_report.get('status')!r} mode={source_report.get('mode')!r}"
        )
    source_ids = args.source.joinpath("sample_ids.txt").read_text(encoding="utf-8").splitlines()
    source_phase = np.load(args.source / "phase_probabilities.float16.npy", mmap_mode="r")
    if len(source_ids) != len(source_phase):
        raise ValueError("Source Phase sidecar row mismatch")
    if len(source_ids) != len(set(source_ids)):
        raise ValueError("Source Phase sidecar sample IDs must be unique")
    source_row = {sample_id: row for row, sample_id in enumerate(source_ids)}

    train_ids = official_ids("train")
    validation_ids = official_ids("validation")
    evaluation_ids = set(official_ids("evaluation"))
    ordered_ids = train_ids + validation_ids
    if len(ordered_ids) != len(set(ordered_ids)):
        raise ValueError("Formal train and validation IDs must be disjoint")

    probabilities = np.full((len(ordered_ids), 4), 0.25, dtype=np.float16)
    split_ids = np.empty(len(ordered_ids), dtype=np.uint8)
    split_ids[: len(train_ids)] = 0
    split_ids[len(train_ids) :] = 1
    copied = np.zeros(len(ordered_ids), dtype=bool)
    for row, sample_id in enumerate(ordered_ids):
        source_index = source_row.get(sample_id)
        if source_index is not None:
            probabilities[row] = source_phase[source_index]
            copied[row] = True
        if sample_id in evaluation_ids:
            split_ids[row] = 2

    sample_text = "\n".join(ordered_ids) + "\n"
    args.output.joinpath("sample_ids.txt").write_text(sample_text, encoding="utf-8")
    np.save(args.output / "phase_probabilities.float16.npy", probabilities)
    np.save(args.output / "split_ids.uint8.npy", split_ids)
    report = {
        "status": "PASS",
        "format_version": "phase_only_sidecar_v1",
        "mode": f"{args.mode}_with_uniform_missing",
        "source": str(args.source.resolve()),
        "source_report_sha256": sha256_bytes(source_report_path.read_bytes()),
        "rows": len(ordered_ids),
        "train_rows": int(np.sum(split_ids == 0)),
        "validation_rows": int(np.sum(split_ids == 1)),
        "evaluation_rows": int(np.sum(split_ids == 2)),
        "source_rows": int(np.sum(copied)),
        "uniform_missing_rows": int(np.sum(~copied)),
        "train_source_rows": int(np.sum(copied[: len(train_ids)])),
        "train_uniform_missing_rows": int(np.sum(~copied[: len(train_ids)])),
        "sample_ids_sha256": sha256_bytes(sample_text.encode()),
        "phase_probability_sha256": sha256_bytes(probabilities.tobytes()),
        "split_ids_sha256": sha256_bytes(split_ids.tobytes()),
        "phase_normalized": bool(
            np.allclose(np.sum(probabilities.astype(np.float32), axis=1), 1.0, atol=2e-3)
        ),
        "finite": bool(np.isfinite(probabilities).all()),
        "ground_truth_object_inputs": False,
    }
    if report["train_rows"] != len(train_ids) or not report["finite"] or not report["phase_normalized"]:
        report["status"] = "FAIL"
    args.output.joinpath("report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
