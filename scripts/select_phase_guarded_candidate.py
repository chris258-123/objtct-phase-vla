"""Apply the preregistered 1k-vs-5k guarded adapter selection rule."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, action="append", required=True)
    parser.add_argument("--selection-rule", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.candidate) != 2:
        raise ValueError("Exactly two preregistered candidates are required")

    candidates = []
    validation_hash = None
    for directory in args.candidate:
        report_path = directory / "report.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("status") != "PASS" or not all(report.get("gates", {}).values()):
            raise ValueError(f"Candidate did not pass every offline gate: {directory}")
        if report.get("rollouts_run") != 0 or report.get("test_rows_read") != 0:
            raise ValueError(f"Candidate selection must precede rollout and test access: {directory}")
        if validation_hash is None:
            validation_hash = report["validation_ids_sha256"]
        elif report["validation_ids_sha256"] != validation_hash:
            raise ValueError("Candidates used different validation samples")
        adapter_path = directory / f"adapter_ema_step_{int(report['steps']):04d}.npz"
        candidates.append(
            {
                "directory": str(directory.resolve()),
                "steps": int(report["steps"]),
                "predicted_flow_mse_mean": float(report["predicted_flow_mse_mean"]),
                "predicted_minus_shuffled_bootstrap_95ci": report[
                    "predicted_minus_shuffled_bootstrap_95ci"
                ],
                "predicted_minus_bypass_bootstrap_95ci": report[
                    "predicted_minus_bypass_bootstrap_95ci"
                ],
                "report_sha256": sha256_file(report_path),
                "ema_adapter": str(adapter_path.resolve()),
                "ema_adapter_file_sha256": sha256_file(adapter_path),
                "ema_adapter_parameter_sha256": report["final_ema_trainable"]["sha256"],
                "frozen_parameter_sha256": report["final_ema_frozen"]["sha256"],
            }
        )

    selected = min(candidates, key=lambda item: item["predicted_flow_mse_mean"])
    payload = {
        "status": "PASS",
        "selection_protocol": "phase_guarded_1k_vs_5k_offline_v1",
        "selection_rule": args.selection_rule.read_text(encoding="utf-8").strip(),
        "selection_rule_sha256": sha256_file(args.selection_rule),
        "validation_ids_sha256": validation_hash,
        "candidates": sorted(candidates, key=lambda item: item["steps"]),
        "selected_steps": selected["steps"],
        "selected_ema_adapter": selected["ema_adapter"],
        "selected_ema_adapter_file_sha256": selected["ema_adapter_file_sha256"],
        "selected_ema_adapter_parameter_sha256": selected["ema_adapter_parameter_sha256"],
        "selected_frozen_parameter_sha256": selected["frozen_parameter_sha256"],
        "rollout_eligible": True,
        "rollouts_observed_before_selection": 0,
    }
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
