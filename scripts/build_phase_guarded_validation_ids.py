"""Create a deterministic validation subset from an official Phase sidecar."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sidecar", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=2048)
    args = parser.parse_args()
    if args.rows <= 0:
        raise ValueError("rows must be positive")

    report = json.loads(args.sidecar.joinpath("report.json").read_text(encoding="utf-8"))
    if report.get("status") != "PASS" or report.get("mode") != "predicted_with_uniform_missing":
        raise ValueError("Validation IDs must be built from the PASS official predicted sidecar")
    ids = args.sidecar.joinpath("sample_ids.txt").read_text(encoding="utf-8").splitlines()
    split_ids = np.load(args.sidecar / "split_ids.uint8.npy", allow_pickle=False)
    if len(ids) != len(split_ids) or len(ids) != len(set(ids)):
        raise ValueError("Sidecar sample IDs are invalid")
    validation_ids = [sample_id for sample_id, split in zip(ids, split_ids, strict=True) if split == 1]
    if len(validation_ids) < args.rows:
        raise ValueError("Not enough validation rows")

    salt = "phase-guarded-official-validation-v1/"
    ordered = sorted(validation_ids, key=lambda sample_id: hashlib.sha256((salt + sample_id).encode()).digest())
    selected = ordered[: args.rows]
    payload = "\n".join(selected) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload, encoding="utf-8")
    selection_report = {
        "status": "PASS",
        "protocol": "phase_guarded_official_validation_v1",
        "selection": "sha256_salted_order_first_n",
        "salt": salt,
        "rows": len(selected),
        "source_validation_rows": len(validation_ids),
        "sample_ids_sha256": hashlib.sha256(payload.encode()).hexdigest(),
        "source_sample_ids_sha256": report["sample_ids_sha256"],
        "source_split_ids_sha256": report["split_ids_sha256"],
        "source_report_sha256": sha256_file(args.sidecar / "report.json"),
    }
    args.output.with_suffix(".report.json").write_text(
        json.dumps(selection_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(selection_report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
