"""Independent NumPy audit for a Phase-only sidecar."""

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
    parser.add_argument("--sidecar-dir", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads((args.sidecar_dir / "report.json").read_text(encoding="utf-8"))
    ids = (args.sidecar_dir / "sample_ids.txt").read_text(encoding="utf-8").splitlines()
    phase_path = args.sidecar_dir / "phase_probabilities.float16.npy"
    split_path = args.sidecar_dir / "split_ids.uint8.npy"
    phase = np.load(phase_path, mmap_mode="r")
    split = np.load(split_path, mmap_mode="r")
    forbidden = [p.name for p in args.sidecar_dir.iterdir() if any(
        token in p.name.lower() for token in ("proposal", "visual_slot", "geometry", "router", "track", "object")
    )]
    phase_contract = (
        bool(np.all(phase == 0.0))
        if report.get("mode") == "zero"
        else bool(np.allclose(phase.astype(np.float32).sum(axis=1), 1.0, atol=2e-3))
    )
    gates = {
        "report_pass": report.get("status") == "PASS",
        "shape": phase.shape == (len(ids), 4) and split.shape == (len(ids),),
        "dtype": phase.dtype == np.float16 and split.dtype == np.uint8,
        "finite": bool(np.isfinite(phase).all()),
        "phase_contract": phase_contract,
        "unique_ids": len(ids) == len(set(ids)),
        "hashes": report.get("phase_probability_sha256") == sha256_file(phase_path)
        and report.get("split_ids_sha256") == sha256_file(split_path)
        and report.get("sample_ids_sha256") == hashlib.sha256("\n".join(ids).encode()).hexdigest(),
        "no_forbidden_files": not forbidden,
        "no_forbidden_semantics": all(not report.get(key, True) for key in (
            "ground_truth_object_inputs", "object_name_inputs", "proposal_inputs", "tracked_memory_inputs"
        )),
    }
    audit = {"status": "PASS" if all(gates.values()) else "FAIL", "gates": gates, "rows": len(ids), "forbidden_files": forbidden}
    (args.sidecar_dir / "audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2, sort_keys=True))
    if audit["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
