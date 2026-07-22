"""Freeze the fresh-validation-confirmed Phase-token rollout candidate."""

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
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--candidate-report", type=Path, required=True)
    parser.add_argument("--confirmation-report", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    candidate = json.loads(args.candidate_report.read_text(encoding="utf-8"))
    confirmation = json.loads(args.confirmation_report.read_text(encoding="utf-8"))
    if confirmation.get("status") != "PASS" or not all(confirmation.get("gates", {}).values()):
        raise ValueError("Fresh validation confirmation did not pass every gate")
    if any(
        report.get("test_rows_read") != 0 or report.get("rollouts_run") != 0
        for report in (candidate, confirmation)
    ):
        raise ValueError("Candidate selection must precede test access and rollout")
    if sha256_file(args.adapter) != confirmation["adapter_file_sha256"]:
        raise ValueError("Adapter file differs from the confirmation report")
    if candidate["final_ema_trainable"]["sha256"] != confirmation["adapter_parameter_sha256"]:
        raise ValueError("Adapter parameter fingerprint differs")
    if candidate["final_ema_frozen"]["sha256"] != confirmation["frozen_parameter_sha256"]:
        raise ValueError("Frozen baseline fingerprint differs")

    payload = {
        "status": "PASS",
        "selection_protocol": "phase_token_fresh_confirmation_v1",
        "selected_ema_adapter": str(args.adapter.resolve()),
        "selected_ema_adapter_file_sha256": sha256_file(args.adapter),
        "selected_ema_adapter_parameter_sha256": confirmation["adapter_parameter_sha256"],
        "selected_frozen_parameter_sha256": confirmation["frozen_parameter_sha256"],
        "candidate_report_sha256": sha256_file(args.candidate_report),
        "confirmation_report_sha256": sha256_file(args.confirmation_report),
        "confirmation_validation_ids_sha256": confirmation["validation_ids_sha256"],
        "contract_sha256": sha256_file(args.contract),
        "rollout_eligible": True,
        "rollouts_observed_before_selection": 0,
        "test_rows_read_before_selection": 0,
    }
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
