"""Audit a candidate against the frozen official 400-case LIBERO baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
from openpi_client import deployment_provenance

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
TASKS_PER_SUITE = 10
INITIAL_STATES_PER_TASK = 10
TOTAL_TASKS = len(SUITES) * TASKS_PER_SUITE
TOTAL_EPISODES = TOTAL_TASKS * INITIAL_STATES_PER_TASK

BASELINE_AUDIT_SCHEMA = "object_progress_user_requested_libero_400_audit_v1"
CANDIDATE_AUDIT_SCHEMA = "object_progress_candidate_libero_400_audit_v1"
BASELINE_CONDITION = "official_baseline"
CANDIDATE_CONDITION = "object_progress_deployment_candidate"
BASELINE_SUCCESSES = 388
BASELINE_TASK_MACRO_SUCCESS_RATE = 0.97
MINIMUM_CANDIDATE_SUCCESSES = BASELINE_SUCCESSES + 1
CANDIDATE_CLIENT_MODE = "object_progress_online_v2"
BASELINE_AUDIT_SHA256 = "55f8e52fa1b0fc44b4897c508ee0e0874743bc5f9e8febc65d41aa0b8f344fdb"
BASELINE_EPISODE_REPORT_TREE_SHA256 = "b922c5047a1352b2e27edbcadbdf5df8aa78ae221bf74400fa7b3ac13f190dfc"
BASELINE_EPISODE_REPORTS_SHA256 = "71ea7551517fb0ddb1d880defb1b9c3c1deb6b1672118eaeec57a9ad38a8b37e"

FROZEN_PROTOCOL = {
    "horizontal_flip_input": False,
    "initial_states_per_task": INITIAL_STATES_PER_TASK,
    "max_policy_steps": {
        "libero_10": 520,
        "libero_goal": 300,
        "libero_object": 280,
        "libero_spatial": 220,
    },
    "noise_protocol": deployment_provenance.MATCHED_NOISE_PROTOCOL,
    "replan_steps": 5,
    "seed": 7,
    "suites": list(SUITES),
    "tasks_per_suite": TASKS_PER_SUITE,
    "wait_steps": 10,
}

_BASELINE_AUDIT_FIELDS = {
    "condition",
    "episode_reports_sha256",
    "episodes",
    "errors",
    "micro_success_rate",
    "per_suite",
    "per_task_success_rate",
    "protocol",
    "schema",
    "single_suite_claim_gate_note",
    "status",
    "successes",
    "task_macro_success_rate",
    "user_requested_protocol_complete",
}
_SHA256_RE = re.compile(r"[0-9a-f]{64}")


def _require(condition: object, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _read_json(path: Path) -> dict[str, Any]:
    _require(path.is_file(), f"Required JSON file is missing: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    _require(isinstance(payload, dict), f"JSON root must be an object: {path}")
    return payload


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def expected_noise_sha256(suite: str, task_id: int, initial_state_index: int, request_index: int) -> str:
    rollout_key = f"{suite}/{task_id}/{initial_state_index}/{request_index}"
    digest = hashlib.sha256(f"{FROZEN_PROTOCOL['noise_protocol']}|{rollout_key}".encode()).digest()
    seed = int.from_bytes(digest[:8], "little")
    noise = np.random.default_rng(seed).standard_normal((10, 32), dtype=np.float32)
    return hashlib.sha256(noise.tobytes()).hexdigest()


def _episode_path(root: Path, suite: str, task_id: int, initial_state_index: int) -> Path:
    return root / suite / f"task_{task_id:02d}" / f"initial_{initial_state_index:02d}.json"


def _expected_episode_paths(root: Path) -> dict[tuple[str, int, int], Path]:
    return {
        (suite, task_id, initial_state_index): _episode_path(root, suite, task_id, initial_state_index)
        for suite in SUITES
        for task_id in range(TASKS_PER_SUITE)
        for initial_state_index in range(INITIAL_STATES_PER_TASK)
    }


def episode_report_tree_sha256(root: Path, paths: dict[tuple[str, int, int], Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths.values()):
        relative_path = path.relative_to(root).as_posix()
        digest.update(f"{relative_path}\0{sha256_file(path)}\n".encode())
    return digest.hexdigest()


def _require_exact_episode_set(root: Path, expected_paths: dict[tuple[str, int, int], Path]) -> None:
    expected = {path.resolve() for path in expected_paths.values()}
    observed = {path.resolve() for path in root.glob("libero_*/task_*/initial_*.json")}
    missing = sorted(str(path) for path in expected - observed)
    unexpected = sorted(str(path) for path in observed - expected)
    _require(not missing and not unexpected, f"Episode report set differs: missing={missing}, unexpected={unexpected}")


def _require_int(value: Any, expected: int, label: str) -> None:
    _require(type(value) is int and value == expected, f"{label} must equal {expected}, got {value!r}")


def _require_rate(value: Any, expected: float, label: str) -> None:
    _require(type(value) is float and math.isclose(value, expected, abs_tol=1e-12), f"{label} differs: {value!r}")


def _validate_episode(
    report: dict[str, Any],
    *,
    path: Path,
    condition: str,
    suite: str,
    task_id: int,
    initial_state_index: int,
    required_client_mode: str | None,
    required_deployment: dict[str, Any] | None,
) -> None:
    label = str(path)
    _require(report.get("condition") == condition, f"Condition differs in {label}")
    _require(report.get("suite") == suite, f"Suite identity differs in {label}")
    _require_int(report.get("task_id"), task_id, f"task_id in {label}")
    _require_int(report.get("initial_state_index"), initial_state_index, f"initial_state_index in {label}")
    _require(report.get("status") == "PASS", f"Episode report is not PASS: {label}")
    _require(report.get("error") is None, f"Episode has a runtime error: {label}")
    if required_client_mode is not None:
        _require(report.get("client_mode") == required_client_mode, f"Candidate client_mode differs in {label}")
    if required_deployment is not None:
        _require(report.get("deployment") == required_deployment, f"Candidate deployment identity differs in {label}")
        _require(report.get("protocol") == FROZEN_PROTOCOL, f"Candidate frozen protocol differs in {label}")
    _require(type(report.get("success")) is bool, f"success must be boolean in {label}")
    _require_int(report.get("env_seed"), FROZEN_PROTOCOL["seed"], f"env_seed in {label}")
    _require_int(report.get("wait_steps"), FROZEN_PROTOCOL["wait_steps"], f"wait_steps in {label}")
    _require_int(report.get("replan_steps"), FROZEN_PROTOCOL["replan_steps"], f"replan_steps in {label}")
    _require(
        report.get("horizontal_flip_input") is FROZEN_PROTOCOL["horizontal_flip_input"],
        f"horizontal_flip_input differs in {label}",
    )
    _require_int(
        report.get("max_policy_steps"),
        FROZEN_PROTOCOL["max_policy_steps"][suite],
        f"max_policy_steps in {label}",
    )
    _require(report.get("noise_protocol") == FROZEN_PROTOCOL["noise_protocol"], f"noise protocol differs in {label}")
    _require(
        isinstance(report.get("initial_state_sha256"), str)
        and _SHA256_RE.fullmatch(report["initial_state_sha256"]) is not None,
        f"initial_state_sha256 is invalid in {label}",
    )
    _require(
        isinstance(report.get("action_sequence_sha256"), str)
        and _SHA256_RE.fullmatch(report["action_sequence_sha256"]) is not None,
        f"action_sequence_sha256 is invalid in {label}",
    )
    _require(
        isinstance(report.get("task_description"), str) and report["task_description"], f"Task is missing in {label}"
    )
    queries = report.get("queries")
    _require(type(queries) is int and queries > 0, f"queries must be a positive integer in {label}")
    noise_hashes = report.get("noise_sha256_by_query")
    _require(
        isinstance(noise_hashes, list) and len(noise_hashes) == queries, f"Noise records are incomplete in {label}"
    )
    _require(
        all(isinstance(value, str) and _SHA256_RE.fullmatch(value) is not None for value in noise_hashes),
        f"Noise SHA256 is invalid in {label}",
    )
    executed_steps = report.get("executed_policy_steps")
    _require(
        type(executed_steps) is int and 0 < executed_steps <= report["max_policy_steps"],
        f"executed_policy_steps is outside the frozen budget in {label}",
    )
    _require(
        queries == math.ceil(executed_steps / FROZEN_PROTOCOL["replan_steps"]),
        f"queries does not match executed_policy_steps and frozen replan_steps in {label}",
    )
    if report["success"] is False:
        _require(
            executed_steps == report["max_policy_steps"],
            f"Unsuccessful episode stopped before the frozen step budget in {label}",
        )


def _load_episode_reports(
    root: Path,
    condition: str,
    *,
    required_client_mode: str | None = None,
    required_deployment: dict[str, Any] | None = None,
) -> tuple[dict[tuple[str, int, int], dict[str, Any]], str]:
    expected_paths = _expected_episode_paths(root)
    _require_exact_episode_set(root, expected_paths)
    reports = {}
    for key, path in expected_paths.items():
        suite, task_id, initial_state_index = key
        report = _read_json(path)
        _validate_episode(
            report,
            path=path,
            condition=condition,
            suite=suite,
            task_id=task_id,
            initial_state_index=initial_state_index,
            required_client_mode=required_client_mode,
            required_deployment=required_deployment,
        )
        reports[key] = report
    return reports, episode_report_tree_sha256(root, expected_paths)


def _summarize(reports: dict[tuple[str, int, int], dict[str, Any]]) -> dict[str, Any]:
    per_suite = {}
    per_task_success_rate = {}
    for suite in SUITES:
        suite_reports = [report for key, report in reports.items() if key[0] == suite]
        suite_successes = sum(report["success"] for report in suite_reports)
        per_suite[suite] = {
            "episodes": len(suite_reports),
            "success_rate": suite_successes / len(suite_reports),
            "successes": suite_successes,
        }
        per_task_success_rate[suite] = {
            f"task_{task_id:02d}": sum(
                reports[(suite, task_id, initial_state_index)]["success"]
                for initial_state_index in range(INITIAL_STATES_PER_TASK)
            )
            / INITIAL_STATES_PER_TASK
            for task_id in range(TASKS_PER_SUITE)
        }
    successes = sum(report["success"] for report in reports.values())
    task_rates = [rate for suite_rates in per_task_success_rate.values() for rate in suite_rates.values()]
    return {
        "episodes": len(reports),
        "micro_success_rate": successes / len(reports),
        "per_suite": per_suite,
        "per_task_success_rate": per_task_success_rate,
        "successes": successes,
        "task_macro_success_rate": sum(task_rates) / len(task_rates),
    }


def _validate_block_summaries(
    root: Path,
    condition: str,
    summary: dict[str, Any],
    *,
    required_client_mode: str | None = None,
    required_deployment: dict[str, Any] | None = None,
) -> None:
    expected_paths = {root / suite / "block_00_10_summary.json" for suite in SUITES}
    observed_paths = set(root.glob("libero_*/block_*_summary.json"))
    _require(
        {path.resolve() for path in expected_paths} == {path.resolve() for path in observed_paths},
        "Block summary set must contain exactly one block_00_10_summary.json per frozen suite",
    )
    for suite in SUITES:
        path = root / suite / "block_00_10_summary.json"
        report = _read_json(path)
        label = str(path)
        _require(report.get("condition") == condition, f"Block condition differs: {label}")
        _require(report.get("suite") == suite, f"Block suite differs: {label}")
        _require(report.get("scope") == "STAGE3E_ROLLOUT_BLOCK", f"Block scope differs: {label}")
        _require(report.get("status") == "PASS", f"Block report is not PASS: {label}")
        if required_client_mode is not None:
            _require(report.get("client_mode") == required_client_mode, f"Candidate block client_mode differs: {label}")
        if required_deployment is not None:
            _require(
                report.get("deployment") == required_deployment,
                f"Candidate block deployment identity differs: {label}",
            )
            _require(report.get("protocol") == FROZEN_PROTOCOL, f"Candidate block frozen protocol differs: {label}")
        _require_int(report.get("episodes"), 100, f"block episodes in {label}")
        _require_int(report.get("errors"), 0, f"block errors in {label}")
        _require_int(report.get("task_start"), 0, f"block task_start in {label}")
        _require_int(report.get("task_stop"), TASKS_PER_SUITE, f"block task_stop in {label}")
        _require_int(report.get("initial_state_start"), 0, f"block initial_state_start in {label}")
        _require_int(report.get("initial_state_stop"), INITIAL_STATES_PER_TASK, f"block initial_state_stop in {label}")
        _require(
            report.get("horizontal_flip_input") is FROZEN_PROTOCOL["horizontal_flip_input"],
            f"Block horizontal flip differs: {label}",
        )
        _require(report.get("noise_protocol") == FROZEN_PROTOCOL["noise_protocol"], f"Block noise differs: {label}")
        _require(report.get("success_rate_claim_authorized") is False, f"Block claim gate was changed: {label}")
        suite_summary = summary["per_suite"][suite]
        _require_int(report.get("successes"), suite_summary["successes"], f"block successes in {label}")
        _require_rate(report.get("diagnostic_success_rate"), suite_summary["success_rate"], f"block rate in {label}")


def _validate_baseline_audit(audit: dict[str, Any], summary: dict[str, Any]) -> None:
    _require(set(audit) == _BASELINE_AUDIT_FIELDS, "Baseline audit schema fields changed")
    _require(audit.get("schema") == BASELINE_AUDIT_SCHEMA, "Baseline audit schema changed")
    _require(audit.get("condition") == BASELINE_CONDITION, "Baseline condition changed")
    _require(audit.get("status") == "PASS", "Baseline audit is not PASS")
    _require(audit.get("errors") == [], "Baseline audit contains errors")
    _require(audit.get("user_requested_protocol_complete") is True, "Baseline protocol is incomplete")
    _require(audit.get("protocol") == FROZEN_PROTOCOL, "Baseline protocol differs from the frozen protocol")
    _require(audit.get("episode_reports_sha256") == BASELINE_EPISODE_REPORTS_SHA256, "Baseline report digest changed")
    _require_int(audit.get("episodes"), TOTAL_EPISODES, "baseline episodes")
    _require_int(audit.get("successes"), BASELINE_SUCCESSES, "baseline successes")
    _require_rate(audit.get("micro_success_rate"), BASELINE_TASK_MACRO_SUCCESS_RATE, "baseline micro rate")
    _require_rate(audit.get("task_macro_success_rate"), BASELINE_TASK_MACRO_SUCCESS_RATE, "baseline task-macro rate")
    for field in ("episodes", "successes"):
        _require(audit.get(field) == summary[field], f"Baseline audit {field} does not match episode reports")
    for field in ("micro_success_rate", "task_macro_success_rate"):
        _require_rate(audit.get(field), summary[field], f"Baseline audit {field}")
    _require(audit.get("per_suite") == summary["per_suite"], "Baseline per-suite summary differs from reports")
    _require(
        audit.get("per_task_success_rate") == summary["per_task_success_rate"],
        "Baseline per-task summary differs from reports",
    )


def audit_candidate(
    baseline_root: Path,
    candidate_root: Path,
    candidate_condition: str,
    deployment_manifest: Path,
    *,
    expected_baseline_audit_sha256: str = BASELINE_AUDIT_SHA256,
    expected_baseline_report_tree_sha256: str = BASELINE_EPISODE_REPORT_TREE_SHA256,
) -> dict[str, Any]:
    baseline_root = baseline_root.resolve()
    candidate_root = candidate_root.resolve()
    _require(candidate_condition == CANDIDATE_CONDITION, f"Candidate condition must equal {CANDIDATE_CONDITION}")
    release_identity = deployment_provenance.deployment_identity(deployment_manifest)

    baseline_audit_path = baseline_root / "baseline_400_audit.json"
    _require(
        sha256_file(baseline_audit_path) == expected_baseline_audit_sha256,
        "Baseline audit SHA256 differs from the immutable official audit",
    )
    baseline_audit = _read_json(baseline_audit_path)
    baseline_reports, baseline_tree_sha256 = _load_episode_reports(baseline_root, BASELINE_CONDITION)
    _require(
        baseline_tree_sha256 == expected_baseline_report_tree_sha256,
        "Baseline episode report tree differs from the immutable official reports",
    )
    baseline_summary = _summarize(baseline_reports)
    _validate_baseline_audit(baseline_audit, baseline_summary)
    _validate_block_summaries(baseline_root, BASELINE_CONDITION, baseline_summary)

    candidate_reports, candidate_tree_sha256 = _load_episode_reports(
        candidate_root,
        candidate_condition,
        required_client_mode=CANDIDATE_CLIENT_MODE,
        required_deployment=release_identity,
    )
    candidate_summary = _summarize(candidate_reports)
    _validate_block_summaries(
        candidate_root,
        candidate_condition,
        candidate_summary,
        required_client_mode=CANDIDATE_CLIENT_MODE,
        required_deployment=release_identity,
    )

    for key, baseline_report in baseline_reports.items():
        candidate_report = candidate_reports[key]
        identity = f"{key[0]}/task_{key[1]:02d}/initial_{key[2]:02d}"
        _require(
            candidate_report["initial_state_sha256"] == baseline_report["initial_state_sha256"],
            f"Initial-state identity differs from baseline: {identity}",
        )
        _require(
            candidate_report["task_description"] == baseline_report["task_description"],
            f"Task description differs from baseline: {identity}",
        )
        expected_candidate_noise = [
            expected_noise_sha256(key[0], key[1], key[2], request_index)
            for request_index in range(candidate_report["queries"])
        ]
        _require(
            candidate_report["noise_sha256_by_query"] == expected_candidate_noise,
            f"Candidate noise differs from canonical Stage3E rollout keys: {identity}",
        )
        shared_queries = min(baseline_report["queries"], candidate_report["queries"])
        _require(shared_queries > 0, f"No shared matched-noise query exists: {identity}")
        _require(
            candidate_report["noise_sha256_by_query"][:shared_queries]
            == baseline_report["noise_sha256_by_query"][:shared_queries],
            f"Matched-noise common prefix differs from baseline: {identity}",
        )

    strictly_exceeds = (
        candidate_summary["successes"] >= MINIMUM_CANDIDATE_SUCCESSES
        and candidate_summary["task_macro_success_rate"] > BASELINE_TASK_MACRO_SUCCESS_RATE
    )
    gates = {
        "all_400_candidate_episode_reports_pass": True,
        "all_4_candidate_block_reports_pass": True,
        "candidate_has_zero_runtime_errors": True,
        "candidate_condition_is_object_progress_deployment_candidate": True,
        "candidate_client_mode_is_object_progress_online_v2": True,
        "exact_4_suites_x_10_tasks_x_10_initial_states": True,
        "frozen_rollout_protocol_matches": True,
        "initial_state_identity_matches_baseline_case_by_case": True,
        "matched_noise_common_prefix_matches_baseline_case_by_case": True,
        "all_candidate_noise_matches_canonical_stage3e_keys": True,
        "strictly_exceeds_official_baseline": strictly_exceeds,
    }
    return {
        "schema": CANDIDATE_AUDIT_SCHEMA,
        "status": "PASS" if all(gates.values()) else "FAIL",
        "condition": candidate_condition,
        "baseline": {
            "audit_sha256": expected_baseline_audit_sha256,
            "condition": BASELINE_CONDITION,
            "episode_report_tree_sha256": baseline_tree_sha256,
            "successes": BASELINE_SUCCESSES,
            "task_macro_success_rate": BASELINE_TASK_MACRO_SUCCESS_RATE,
        },
        "candidate_episode_report_tree_sha256": candidate_tree_sha256,
        "deployment": release_identity,
        "comparison": {
            "minimum_successes_to_strictly_exceed": MINIMUM_CANDIDATE_SUCCESSES,
            "strictly_exceeds_baseline": strictly_exceeds,
            "success_delta": candidate_summary["successes"] - BASELINE_SUCCESSES,
            "task_macro_success_rate_delta": (
                candidate_summary["task_macro_success_rate"] - BASELINE_TASK_MACRO_SUCCESS_RATE
            ),
        },
        "episodes": candidate_summary["episodes"],
        "errors": [],
        "gates": gates,
        "micro_success_rate": candidate_summary["micro_success_rate"],
        "per_suite": candidate_summary["per_suite"],
        "per_task_success_rate": candidate_summary["per_task_success_rate"],
        "protocol": FROZEN_PROTOCOL,
        "successes": candidate_summary["successes"],
        "task_macro_success_rate": candidate_summary["task_macro_success_rate"],
        "user_requested_protocol_complete": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--candidate-condition", default=CANDIDATE_CONDITION, choices=(CANDIDATE_CONDITION,))
    parser.add_argument("--deployment-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    report = audit_candidate(
        args.baseline_root,
        args.candidate_root,
        args.candidate_condition,
        args.deployment_manifest,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
