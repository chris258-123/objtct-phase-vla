from __future__ import annotations

import hashlib
import json
from pathlib import Path

import audit_object_progress_candidate_libero_400 as subject
from openpi_client import deployment_provenance
import pytest

CANDIDATE_CONDITION = subject.CANDIDATE_CONDITION


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _episode(
    condition: str,
    suite: str,
    task_id: int,
    initial_state_index: int,
    *,
    success: bool,
    deployment: dict | None = None,
) -> dict:
    identity = f"{suite}/{task_id}/{initial_state_index}"
    queries = 1 if success else subject.FROZEN_PROTOCOL["max_policy_steps"][suite] // 5
    report = {
        "action_sequence_sha256": hashlib.sha256(f"action/{condition}/{identity}".encode()).hexdigest(),
        "condition": condition,
        "env_seed": subject.FROZEN_PROTOCOL["seed"],
        "error": None,
        "executed_policy_steps": 5 if success else subject.FROZEN_PROTOCOL["max_policy_steps"][suite],
        "horizontal_flip_input": subject.FROZEN_PROTOCOL["horizontal_flip_input"],
        "initial_state_index": initial_state_index,
        "initial_state_sha256": hashlib.sha256(f"state/{identity}".encode()).hexdigest(),
        "max_policy_steps": subject.FROZEN_PROTOCOL["max_policy_steps"][suite],
        "noise_protocol": subject.FROZEN_PROTOCOL["noise_protocol"],
        "noise_sha256_by_query": [
            subject.expected_noise_sha256(suite, task_id, initial_state_index, request_index)
            for request_index in range(queries)
        ],
        "queries": queries,
        "replan_steps": subject.FROZEN_PROTOCOL["replan_steps"],
        "status": "PASS",
        "success": success,
        "suite": suite,
        "task_description": f"fixture task {suite}/{task_id}",
        "task_id": task_id,
        "wait_steps": subject.FROZEN_PROTOCOL["wait_steps"],
    }
    if condition != subject.BASELINE_CONDITION:
        report["client_mode"] = subject.CANDIDATE_CLIENT_MODE
        report["deployment"] = deployment
        report["protocol"] = subject.FROZEN_PROTOCOL
    return report


def _write_run(root: Path, condition: str, successes: int, *, deployment: dict | None = None) -> dict:
    reports = {}
    ordinal = 0
    for suite in subject.SUITES:
        suite_successes = 0
        for task_id in range(subject.TASKS_PER_SUITE):
            for initial_state_index in range(subject.INITIAL_STATES_PER_TASK):
                success = ordinal < successes
                report = _episode(
                    condition,
                    suite,
                    task_id,
                    initial_state_index,
                    success=success,
                    deployment=deployment,
                )
                path = root / suite / f"task_{task_id:02d}" / f"initial_{initial_state_index:02d}.json"
                _write_json(path, report)
                reports[(suite, task_id, initial_state_index)] = report
                suite_successes += success
                ordinal += 1
        block = {
            "condition": condition,
            "diagnostic_success_rate": suite_successes / 100,
            "episodes": 100,
            "errors": 0,
            "horizontal_flip_input": subject.FROZEN_PROTOCOL["horizontal_flip_input"],
            "initial_state_start": 0,
            "initial_state_stop": 10,
            "noise_protocol": subject.FROZEN_PROTOCOL["noise_protocol"],
            "scope": "STAGE3E_ROLLOUT_BLOCK",
            "status": "PASS",
            "success_rate_claim_authorized": False,
            "successes": suite_successes,
            "suite": suite,
            "task_start": 0,
            "task_stop": 10,
        }
        if condition != subject.BASELINE_CONDITION:
            block["client_mode"] = subject.CANDIDATE_CLIENT_MODE
            block["deployment"] = deployment
            block["protocol"] = subject.FROZEN_PROTOCOL
        _write_json(root / suite / "block_00_10_summary.json", block)
    return reports


def _write_baseline_audit(root: Path, reports: dict) -> tuple[str, str]:
    summary = subject._summarize(reports)  # noqa: SLF001
    audit = {
        "condition": subject.BASELINE_CONDITION,
        "episode_reports_sha256": subject.BASELINE_EPISODE_REPORTS_SHA256,
        "episodes": summary["episodes"],
        "errors": [],
        "micro_success_rate": summary["micro_success_rate"],
        "per_suite": summary["per_suite"],
        "per_task_success_rate": summary["per_task_success_rate"],
        "protocol": subject.FROZEN_PROTOCOL,
        "schema": subject.BASELINE_AUDIT_SCHEMA,
        "single_suite_claim_gate_note": "fixture",
        "status": "PASS",
        "successes": summary["successes"],
        "task_macro_success_rate": summary["task_macro_success_rate"],
        "user_requested_protocol_complete": True,
    }
    audit_path = root / "baseline_400_audit.json"
    _write_json(audit_path, audit)
    paths = subject._expected_episode_paths(root)  # noqa: SLF001
    return subject.sha256_file(audit_path), subject.episode_report_tree_sha256(root, paths)


def _deployment_manifest(tmp_path: Path) -> tuple[Path, dict]:
    path = tmp_path / "deployment_manifest.json"
    _write_json(
        path,
        {
            "schema": deployment_provenance.DEPLOYMENT_MANIFEST_SCHEMA,
            "status": "PASS",
            "manifest_sha256": "1" * 64,
            "serve_base_config": "pi05_libero",
            "code": {"commit": "2" * 40, "postflight_verified": True},
            "sha256": {"formal_action_checkpoint_tree_sha256": "3" * 64},
        },
    )
    return path, deployment_provenance.deployment_identity(path)


@pytest.fixture
def frozen_runs(tmp_path: Path) -> tuple[Path, Path, Path, str, str]:
    baseline_root = tmp_path / "baseline"
    candidate_root = tmp_path / "candidate"
    deployment_manifest, deployment = _deployment_manifest(tmp_path)
    baseline_reports = _write_run(baseline_root, subject.BASELINE_CONDITION, subject.BASELINE_SUCCESSES)
    _write_run(
        candidate_root,
        CANDIDATE_CONDITION,
        subject.MINIMUM_CANDIDATE_SUCCESSES,
        deployment=deployment,
    )
    audit_sha256, baseline_tree_sha256 = _write_baseline_audit(baseline_root, baseline_reports)
    return baseline_root, candidate_root, deployment_manifest, audit_sha256, baseline_tree_sha256


def _audit(frozen_runs: tuple[Path, Path, Path, str, str]) -> dict:
    baseline_root, candidate_root, deployment_manifest, audit_sha256, baseline_tree_sha256 = frozen_runs
    return subject.audit_candidate(
        baseline_root,
        candidate_root,
        CANDIDATE_CONDITION,
        deployment_manifest,
        expected_baseline_audit_sha256=audit_sha256,
        expected_baseline_report_tree_sha256=baseline_tree_sha256,
    )


def _rewrite_candidate_block(candidate_root: Path, suite: str) -> None:
    successes = 0
    for task_id in range(subject.TASKS_PER_SUITE):
        for initial_state_index in range(subject.INITIAL_STATES_PER_TASK):
            report = json.loads(
                (candidate_root / suite / f"task_{task_id:02d}" / f"initial_{initial_state_index:02d}.json").read_text()
            )
            successes += report["success"]
    path = candidate_root / suite / "block_00_10_summary.json"
    block = json.loads(path.read_text())
    block["successes"] = successes
    block["diagnostic_success_rate"] = successes / 100
    _write_json(path, block)


def test_exact_389_of_400_strictly_exceeds_frozen_baseline(frozen_runs):
    report = _audit(frozen_runs)

    assert report["status"] == "PASS"
    assert report["episodes"] == 400
    assert report["successes"] == 389
    assert report["task_macro_success_rate"] == pytest.approx(0.9725)
    assert report["comparison"] == {
        "minimum_successes_to_strictly_exceed": 389,
        "strictly_exceeds_baseline": True,
        "success_delta": 1,
        "task_macro_success_rate_delta": pytest.approx(0.0025),
    }
    assert all(report["gates"].values())
    assert report["deployment"] == deployment_provenance.deployment_identity(frozen_runs[2])


def test_protocol_valid_388_of_400_fails_only_strict_improvement_gate(frozen_runs):
    _, candidate_root, _, _, _ = frozen_runs
    path = candidate_root / "libero_10" / "task_08" / "initial_08.json"
    episode = json.loads(path.read_text())
    episode["success"] = False
    episode["executed_policy_steps"] = episode["max_policy_steps"]
    episode["queries"] = episode["max_policy_steps"] // episode["replan_steps"]
    episode["noise_sha256_by_query"] = [
        subject.expected_noise_sha256("libero_10", 8, 8, request_index)
        for request_index in range(episode["queries"])
    ]
    _write_json(path, episode)
    _rewrite_candidate_block(candidate_root, "libero_10")

    report = _audit(frozen_runs)

    assert report["status"] == "FAIL"
    assert report["successes"] == 388
    assert report["task_macro_success_rate"] == pytest.approx(0.97)
    assert report["comparison"]["strictly_exceeds_baseline"] is False
    assert report["gates"]["strictly_exceeds_official_baseline"] is False
    assert sum(report["gates"].values()) == len(report["gates"]) - 1


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("env_seed", 8, "env_seed"),
        ("wait_steps", 9, "wait_steps"),
        ("replan_steps", 4, "replan_steps"),
        ("horizontal_flip_input", True, "horizontal_flip_input"),
        ("max_policy_steps", 999, "max_policy_steps"),
        ("noise_protocol", "unmatched", "noise protocol"),
        ("status", "FAIL", "not PASS"),
        ("error", "runtime failure", "runtime error"),
        ("client_mode", "baseline", "client_mode"),
    ],
)
def test_rejects_protocol_or_report_drift(frozen_runs, field, value, error):
    _, candidate_root, _, _, _ = frozen_runs
    path = candidate_root / "libero_spatial" / "task_00" / "initial_00.json"
    episode = json.loads(path.read_text())
    episode[field] = value
    _write_json(path, episode)

    with pytest.raises(ValueError, match=error):
        _audit(frozen_runs)


def test_rejects_case_identity_or_matched_noise_drift(frozen_runs):
    _, candidate_root, _, _, _ = frozen_runs
    path = candidate_root / "libero_object" / "task_03" / "initial_07.json"
    episode = json.loads(path.read_text())
    episode["initial_state_sha256"] = "f" * 64
    _write_json(path, episode)
    with pytest.raises(ValueError, match="Initial-state identity differs"):
        _audit(frozen_runs)

    episode["initial_state_sha256"] = hashlib.sha256(b"state/libero_object/3/7").hexdigest()
    episode["noise_sha256_by_query"] = ["e" * 64]
    _write_json(path, episode)
    with pytest.raises(ValueError, match="canonical Stage3E"):
        _audit(frozen_runs)


def test_rejects_nonprefix_candidate_noise_drift(frozen_runs):
    _, candidate_root, _, _, _ = frozen_runs
    path = candidate_root / "libero_spatial" / "task_00" / "initial_00.json"
    episode = json.loads(path.read_text())
    episode["success"] = False
    episode["executed_policy_steps"] = episode["max_policy_steps"]
    episode["queries"] = episode["max_policy_steps"] // episode["replan_steps"]
    episode["noise_sha256_by_query"] = [
        subject.expected_noise_sha256("libero_spatial", 0, 0, request_index)
        for request_index in range(episode["queries"])
    ]
    episode["noise_sha256_by_query"][1] = "e" * 64
    _write_json(path, episode)
    _rewrite_candidate_block(candidate_root, "libero_spatial")

    with pytest.raises(ValueError, match="canonical Stage3E"):
        _audit(frozen_runs)


def test_rejects_deployment_identity_drift_in_episode_or_block(frozen_runs):
    _, candidate_root, _, _, _ = frozen_runs
    episode_path = candidate_root / "libero_goal" / "task_00" / "initial_00.json"
    episode = json.loads(episode_path.read_text())
    episode["deployment"]["formal_action_checkpoint_tree_sha256"] = "f" * 64
    _write_json(episode_path, episode)
    with pytest.raises(ValueError, match="deployment identity"):
        _audit(frozen_runs)

    episode["deployment"]["formal_action_checkpoint_tree_sha256"] = "3" * 64
    _write_json(episode_path, episode)
    block_path = candidate_root / "libero_goal" / "block_00_10_summary.json"
    block = json.loads(block_path.read_text())
    block["protocol"]["seed"] = 8
    _write_json(block_path, block)
    with pytest.raises(ValueError, match="block frozen protocol"):
        _audit(frozen_runs)


def test_rejects_candidate_block_client_mode_drift(frozen_runs):
    _, candidate_root, _, _, _ = frozen_runs
    path = candidate_root / "libero_spatial" / "block_00_10_summary.json"
    block = json.loads(path.read_text())
    block["client_mode"] = "baseline"
    _write_json(path, block)

    with pytest.raises(ValueError, match="block client_mode"):
        _audit(frozen_runs)


def test_rejects_candidate_condition_or_query_accounting_drift(frozen_runs):
    baseline_root, candidate_root, deployment_manifest, audit_sha256, baseline_tree_sha256 = frozen_runs
    with pytest.raises(ValueError, match="Candidate condition must equal"):
        subject.audit_candidate(
            baseline_root,
            candidate_root,
            "renamed_candidate",
            deployment_manifest,
            expected_baseline_audit_sha256=audit_sha256,
            expected_baseline_report_tree_sha256=baseline_tree_sha256,
        )

    path = candidate_root / "libero_spatial" / "task_00" / "initial_00.json"
    episode = json.loads(path.read_text())
    episode["queries"] = 2
    episode["noise_sha256_by_query"] *= 2
    _write_json(path, episode)
    with pytest.raises(ValueError, match="queries does not match"):
        _audit(frozen_runs)


def test_rejects_missing_case_nonpass_block_or_changed_baseline(frozen_runs):
    baseline_root, candidate_root, deployment_manifest, audit_sha256, baseline_tree_sha256 = frozen_runs
    missing = candidate_root / "libero_goal" / "task_09" / "initial_09.json"
    missing.unlink()
    with pytest.raises(ValueError, match="Episode report set differs"):
        _audit(frozen_runs)

    deployment = deployment_provenance.deployment_identity(deployment_manifest)
    _write_json(
        missing,
        _episode(CANDIDATE_CONDITION, "libero_goal", 9, 9, success=False, deployment=deployment),
    )
    block_path = candidate_root / "libero_goal" / "block_00_10_summary.json"
    block = json.loads(block_path.read_text())
    block["status"] = "FAIL"
    _write_json(block_path, block)
    with pytest.raises(ValueError, match="Block report is not PASS"):
        _audit(frozen_runs)

    baseline_audit_path = baseline_root / "baseline_400_audit.json"
    baseline_audit = json.loads(baseline_audit_path.read_text())
    baseline_audit["successes"] = 387
    _write_json(baseline_audit_path, baseline_audit)
    with pytest.raises(ValueError, match="immutable official audit"):
        subject.audit_candidate(
            baseline_root,
            candidate_root,
            CANDIDATE_CONDITION,
            deployment_manifest,
            expected_baseline_audit_sha256=audit_sha256,
            expected_baseline_report_tree_sha256=baseline_tree_sha256,
        )
