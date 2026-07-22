"""Finalize the 40-task, one-state formal Phase-MoE coverage block."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--phase-condition", default="phase_moe_predicted")
    args = parser.parse_args()
    conditions = ("baseline_30k", args.phase_condition)
    reports: dict[str, dict[tuple[str, int, int], dict]] = {}
    report_hashes = {}
    for condition in conditions:
        values = {}
        for suite in SUITES:
            for task_id in range(10):
                path = args.root / "results" / condition / suite / f"task_{task_id:02d}" / "initial_00.json"
                report = json.loads(path.read_text(encoding="utf-8"))
                key = (suite, task_id, 0)
                actual = (
                    report.get("condition"), report.get("suite"), report.get("task_id"),
                    report.get("initial_state_index"),
                )
                if actual != (condition, suite, task_id, 0) or key in values:
                    raise ValueError(f"Episode identity differs or is duplicated: {path}")
                values[key] = report
                report_hashes[f"{condition}/{suite}/task_{task_id:02d}/initial_00"] = sha256_file(path)
        reports[condition] = values

    expected = {(suite, task_id, 0) for suite in SUITES for task_id in range(10)}
    all_pass = all(
        report["status"] == "PASS" and report["error"] is None
        for values in reports.values()
        for report in values.values()
    )
    identities_match = all(set(values) == expected for values in reports.values())
    initial_states_match = all(
        reports["baseline_30k"][key]["initial_state_sha256"]
        == reports[args.phase_condition][key]["initial_state_sha256"]
        for key in expected
    )
    horizontal_flip_enabled = all(
        report.get("horizontal_flip_input") is True
        for values in reports.values()
        for report in values.values()
    )
    noise_prefixes_match = True
    for key in expected:
        baseline_noise = reports["baseline_30k"][key]["noise_sha256_by_query"]
        phase_noise = reports[args.phase_condition][key]["noise_sha256_by_query"]
        shared = min(len(baseline_noise), len(phase_noise))
        noise_prefixes_match &= shared > 0 and baseline_noise[:shared] == phase_noise[:shared]
    complete_query_records = all(
        report["queries"] > 0 and len(report["noise_sha256_by_query"]) == report["queries"]
        for values in reports.values()
        for report in values.values()
    )
    telemetry_path = args.root / f"{args.phase_condition}_telemetry.jsonl"
    telemetry = [json.loads(line) for line in telemetry_path.read_text(encoding="utf-8").splitlines()]
    expected_phase_queries = sum(report["queries"] for report in reports[args.phase_condition].values())
    phase_telemetry_valid = (
        len(telemetry) == expected_phase_queries
        and all(row["finite_actions"] for row in telemetry)
        and all(abs(sum(row["phase"]) - 1.0) <= 2e-3 for row in telemetry)
    )
    action_changes = sum(
        reports["baseline_30k"][key]["action_sequence_sha256"]
        != reports[args.phase_condition][key]["action_sequence_sha256"]
        for key in expected
    )
    gates = {
        "all_80_episode_reports_pass": all_pass,
        "exact_40_episode_identities_per_condition": identities_match,
        "initial_state_sha_matches": initial_states_match,
        "horizontal_flip_enabled_for_all_episodes": horizontal_flip_enabled,
        "matched_noise_common_prefix_sha_matches": noise_prefixes_match,
        "positive_queries_and_complete_noise_records": complete_query_records,
        "phase_telemetry_complete_and_finite": phase_telemetry_valid,
        "conditioned_actions_differ_from_baseline": action_changes > 0,
    }
    per_condition = {}
    for condition, values in reports.items():
        per_condition[condition] = {
            "episodes": len(values),
            "successes_diagnostic_only": int(sum(report["success"] for report in values.values())),
            "per_suite_successes_out_of_10_diagnostic_only": {
                suite: int(sum(values[(suite, task_id, 0)]["success"] for task_id in range(10)))
                for suite in SUITES
            },
            "mean_executed_policy_steps": float(
                np.mean([report["executed_policy_steps"] for report in values.values()])
            ),
            "mean_queries": float(np.mean([report["queries"] for report in values.values()])),
        }
    report = {
        "status": "PASS" if all(gates.values()) else "FAIL",
        "scope": "FORTY_TASK_ONE_STATE_COVERAGE_DIAGNOSTIC_NO_SUCCESS_RATE_CLAIM",
        "gates": gates,
        "per_condition": per_condition,
        "conditioned_action_sha_differences_vs_baseline": action_changes,
        "conditioned_policy": args.phase_condition,
        "episode_report_sha256": report_hashes,
        "rollouts_run": 80,
        "rollouts_per_condition": 40,
        "success_rate_claim_authorized": False,
    }
    output = args.root / "final_report.json"
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
