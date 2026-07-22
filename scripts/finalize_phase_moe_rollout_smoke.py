"""Validate the matched baseline/Phase-MoE rollout smoke outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_episode(root: Path, condition: str) -> dict:
    path = root / "results" / condition / "libero_spatial" / "task_00" / "initial_00.json"
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    baseline = load_episode(args.root, "baseline_30k")
    phase_moe = load_episode(args.root, "phase_moe_predicted")
    shared_queries = min(baseline["queries"], phase_moe["queries"])
    checks = {
        "both_pass": baseline["status"] == phase_moe["status"] == "PASS",
        "no_exceptions": baseline["error"] is None and phase_moe["error"] is None,
        "same_initial_state": baseline["initial_state_sha256"] == phase_moe["initial_state_sha256"],
        "horizontal_flip_enabled": baseline.get("horizontal_flip_input") is True
        and phase_moe.get("horizontal_flip_input") is True,
        "same_noise_for_shared_queries": shared_queries > 0
        and baseline["noise_sha256_by_query"][:shared_queries]
        == phase_moe["noise_sha256_by_query"][:shared_queries],
        "queries_present": baseline["queries"] > 0 and phase_moe["queries"] > 0,
    }
    telemetry_path = args.root / "phase_moe_predicted_telemetry.jsonl"
    telemetry = [json.loads(line) for line in telemetry_path.read_text(encoding="utf-8").splitlines()]
    checks.update(
        telemetry_present=len(telemetry) == phase_moe["queries"],
        finite_actions=bool(telemetry) and all(row["finite_actions"] for row in telemetry),
        phase_probabilities_valid=bool(telemetry)
        and all(abs(sum(row["phase"]) - 1.0) <= 2e-3 for row in telemetry),
    )
    report = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "scope": "PHASE_MOE_FORMAL_MATCHED_SINGLE_EPISODE_SMOKE",
        "checks": checks,
        "shared_noise_queries": shared_queries,
        "baseline": baseline,
        "phase_moe": phase_moe,
        "success_rate_claim_authorized": False,
    }
    output = args.root / "final_report.json"
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
