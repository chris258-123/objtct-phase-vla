"""Validate one matched guarded rollout against the frozen corrected baseline episode."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--guarded", type=Path, required=True)
    parser.add_argument("--telemetry", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    guarded = json.loads(args.guarded.read_text(encoding="utf-8"))
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    telemetry = [json.loads(line) for line in args.telemetry.read_text(encoding="utf-8").splitlines()]
    identity_fields = (
        "suite",
        "task_id",
        "initial_state_index",
        "initial_state_sha256",
        "env_seed",
        "wait_steps",
        "replan_steps",
        "noise_protocol",
        "horizontal_flip_input",
    )
    shared_queries = min(baseline["queries"], guarded["queries"])
    gates = {
        "baseline_report_pass": baseline.get("status") == "PASS",
        "guarded_report_pass": guarded.get("status") == "PASS",
        "conditions_correct": baseline.get("condition") == "baseline_30k"
        and guarded.get("condition") == "phase_guarded_predicted",
        "matched_episode_identity": all(baseline.get(field) == guarded.get(field) for field in identity_fields),
        "correct_hflip": baseline.get("horizontal_flip_input") is True
        and guarded.get("horizontal_flip_input") is True,
        "shared_noise_prefix_equal": baseline["noise_sha256_by_query"][:shared_queries]
        == guarded["noise_sha256_by_query"][:shared_queries],
        "no_runtime_errors": baseline.get("error") is None and guarded.get("error") is None,
        "telemetry_complete": len(telemetry) == guarded["queries"],
        "telemetry_finite": bool(telemetry) and all(row.get("finite_actions") is True for row in telemetry),
        "telemetry_condition": all(row.get("condition") == "phase_guarded_predicted" for row in telemetry),
        "telemetry_noise_equal": [row.get("noise_sha256") for row in telemetry]
        == guarded["noise_sha256_by_query"],
        "selection_locked": selection.get("status") == "PASS"
        and selection.get("rollout_eligible") is True
        and selection.get("rollouts_observed_before_selection") == 0,
    }
    report = {
        "status": "PASS" if all(gates.values()) else "FAIL",
        "scope": "PHASE_GUARDED_SINGLE_EPISODE_MATCHED_SMOKE_NO_SUCCESS_RATE_CLAIM",
        "gates": gates,
        "baseline_success": baseline["success"],
        "guarded_success": guarded["success"],
        "baseline_steps": baseline["executed_policy_steps"],
        "guarded_steps": guarded["executed_policy_steps"],
        "baseline_queries": baseline["queries"],
        "guarded_queries": guarded["queries"],
        "shared_queries": shared_queries,
        "selected_steps": selection["selected_steps"],
        "selected_ema_adapter_file_sha256": selection["selected_ema_adapter_file_sha256"],
        "success_rate_claim_authorized": False,
    }
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
