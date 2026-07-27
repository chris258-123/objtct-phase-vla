from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import refit_object_progress_deployment as subject


def test_query_resume_reuses_completed_stage_and_executes_query(tmp_path):
    reused_log = tmp_path / "reused.log"
    subject.run(
        [sys.executable, "-c", "raise SystemExit(9)"],
        stage="detector",
        start_stage="query",
        cwd=tmp_path,
        log=reused_log,
        pythonpath="",
    )
    assert not reused_log.exists()

    query_log = tmp_path / "query.log"
    subject.run(
        [sys.executable, "-c", "print('query-pass')"],
        stage="query",
        start_stage="query",
        cwd=tmp_path,
        log=query_log,
        pythonpath="",
    )
    assert query_log.read_text(encoding="utf-8") == "query-pass\n"


def test_finalize_resume_reuses_query_stage(tmp_path):
    query_log = tmp_path / "query.log"
    subject.run(
        [sys.executable, "-c", "raise SystemExit(9)"],
        stage="query",
        start_stage="finalize",
        cwd=tmp_path,
        log=query_log,
        pythonpath="",
    )
    assert not query_log.exists()


def _record(record: str, **fields):
    return {
        "schema": subject.FORMAL_EVIDENCE_SCHEMA,
        "version": 2,
        "record": record,
        **fields,
    }


def _write_jsonl(path: Path, records) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, sort_keys=True) + "\n")


def _formal_records():
    trainable = {"sha256": "1" * 64}
    frozen = {"sha256": "2" * 64}
    full = {"sha256": "3" * 64}
    yield _record(
        "run",
        config=subject.FORMAL_CONFIG,
        exp_name=subject.FORMAL_EXP_NAME,
        git_commit="f" * 40,
        num_train_steps=subject.FORMAL_STEPS,
        start_step=0,
    )
    yield _record(
        "params",
        state_step=0,
        milestones=["state0"],
        trainable_params=trainable,
        frozen_params=frozen,
        full_params=full,
    )
    for state_step in range(1, subject.FORMAL_STEPS + 1):
        yield _record("metrics", step=state_step - 1, state_step=state_step, metrics={})
        if state_step == 100:
            yield _record(
                "params", state_step=state_step, milestones=["state100"], trainable_params=trainable
            )
        if state_step == subject.FORMAL_STEPS:
            yield _record(
                "params",
                state_step=state_step,
                milestones=["final"],
                trainable_params=trainable,
                frozen_params=frozen,
                full_params=full,
            )
    yield _record(
        "complete",
        state_step=subject.FORMAL_STEPS,
        metric_count=subject.FORMAL_STEPS,
        params_state_steps=[0, 100, subject.FORMAL_STEPS],
        final_trainable_params=trainable,
        final_frozen_params=frozen,
        final_full_params=full,
    )


def _committed_checkpoint(root: Path) -> Path:
    checkpoint = root / str(subject.FORMAL_STEPS - 1)
    checkpoint.mkdir(parents=True)
    (checkpoint / subject.ORBAX_STEP_METADATA).write_text(
        json.dumps({"commit_timestamp_nsecs": 123}), encoding="utf-8"
    )
    for item in ("params", "train_state"):
        (checkpoint / item).mkdir()
        (checkpoint / item / subject.ORBAX_ITEM_METADATA).write_text("{}", encoding="utf-8")
    return checkpoint


def test_episode_set_fingerprint_is_order_independent():
    assert subject.episode_set_sha256(["b", "a"]) == subject.episode_set_sha256(["a", "b"])
    assert subject.episode_set_sha256(["a", "b"]) != subject.episode_set_sha256(["a", "c"])


def test_runtime_stage_map_routes_only_visual_slot_extraction_to_jax(tmp_path):
    torch_python = tmp_path / "torch-python"
    jax_python = tmp_path / "jax-python"
    stage_map = subject.resolved_runtime_stage_map(torch_python, jax_python)

    assert stage_map["visual_slots"] == {"runtime": "jax", "executable": str(jax_python)}
    assert set(stage_map) == set(subject.RUNTIME_STAGE_MAP)
    assert all(
        details == {"runtime": "torch", "executable": str(torch_python)}
        for stage, details in stage_map.items()
        if stage != "visual_slots"
    )


def test_runtime_preflight_is_injectable_and_binds_absolute_interpreters(tmp_path):
    torch_python = tmp_path / "torch-python"
    jax_python = tmp_path / "jax-python"
    torch_python.write_bytes(b"torch")
    jax_python.write_bytes(b"jax")
    calls = []

    def runner(command, **kwargs):
        calls.append((command, kwargs))
        kind = "torch" if command[0] == str(torch_python) else "jax"
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps({"kind": kind, "executable": command[0]}) + "\n",
            stderr="",
        )

    report = subject.runtime_preflight(torch_python, jax_python, pythonpath="src:scripts", runner=runner)

    assert set(report) == {"torch", "jax"}
    assert len(report["torch"]["executable_sha256"]) == 64
    assert [call[0][0] for call in calls] == [str(torch_python), str(jax_python)]
    assert all(call[1]["env"]["PYTHONPATH"] == "src:scripts" for call in calls)


def test_runtime_preflight_failure_precedes_output_creation(tmp_path, monkeypatch):
    output_root = tmp_path / "deployment"
    torch_python = tmp_path / "torch-python"
    jax_python = tmp_path / "jax-python"
    torch_python.write_bytes(b"torch")
    jax_python.write_bytes(b"jax")
    monkeypatch.setattr(
        subject,
        "parse_args",
        lambda: SimpleNamespace(
            output_root=output_root,
            oof_root=tmp_path / "oof",
            manifest=tmp_path / "manifest.json",
            canonical_root=tmp_path / "canonical",
            torch_python=torch_python,
            jax_python=jax_python,
            formal_evidence=tmp_path / "formal.jsonl",
            formal_checkpoint_root=tmp_path / "checkpoints",
            start_stage="all",
        ),
    )
    monkeypatch.setattr(subject, "require_refit_worktree", lambda _worktree: {})
    monkeypatch.setattr(
        subject,
        "runtime_preflight",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("bad CUDA runtime")),
    )

    with pytest.raises(RuntimeError, match="bad CUDA runtime"):
        subject.main()

    assert not output_root.exists()


def test_refit_worktree_rejects_unknown_untracked_file(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "unknown.txt").write_text("not deployment provenance", encoding="utf-8")

    with pytest.raises(RuntimeError, match="untracked"):
        subject.require_refit_worktree(tmp_path)


def test_formal_release_rejects_nonfinal_or_duplicate_complete(tmp_path):
    evidence = tmp_path / "formal.jsonl"
    checkpoint_root = tmp_path / "checkpoints"
    checkpoint_root.mkdir()
    run = _record(
        "run",
        config=subject.FORMAL_CONFIG,
        exp_name=subject.FORMAL_EXP_NAME,
        num_train_steps=subject.FORMAL_STEPS,
        start_step=0,
    )
    complete = _record(
        "complete",
        state_step=subject.FORMAL_STEPS,
        metric_count=subject.FORMAL_STEPS,
        params_state_steps=[0, 100, subject.FORMAL_STEPS],
    )
    _write_jsonl(evidence, [run, complete, complete])

    with pytest.raises(ValueError, match="exactly one complete"):
        subject.require_formal_release(evidence, checkpoint_root)


def test_formal_parameter_records_reject_mismatched_complete_fingerprint():
    fingerprints = ({"sha256": "1"}, {"sha256": "2"}, {"sha256": "3"})
    records = [
        _record("params", state_step=0, milestones=["state0"]),
        _record("params", state_step=100, milestones=["state100"]),
        _record(
            "params",
            state_step=subject.FORMAL_STEPS,
            milestones=["final"],
            trainable_params=fingerprints[0],
            frozen_params=fingerprints[1],
            full_params=fingerprints[2],
        ),
    ]
    complete = {
        "params_state_steps": [0, 100, subject.FORMAL_STEPS],
        "final_trainable_params": {"sha256": "different"},
        "final_frozen_params": fingerprints[1],
        "final_full_params": fingerprints[2],
    }

    with pytest.raises(ValueError, match="trainable_params differs"):
        subject.validate_formal_parameter_records(records, complete)


def test_formal_release_resolves_committed_orbax_checkpoint_and_manifest(tmp_path):
    evidence = tmp_path / "formal.jsonl"
    checkpoint_root = tmp_path / "checkpoints"
    checkpoint_root.mkdir()
    checkpoint = _committed_checkpoint(checkpoint_root)
    _write_jsonl(evidence, _formal_records())

    release = subject.require_formal_release(evidence, checkpoint_root)
    manifest = subject.formal_training_manifest(release)
    provenance = subject.provenance_manifest_fields(
        release,
        {"torch": {"kind": "torch"}, "jax": {"kind": "jax"}},
        tmp_path / "torch-python",
        tmp_path / "jax-python",
    )

    assert release.checkpoint_dir == checkpoint
    assert release.checkpoint_step == subject.FORMAL_STEPS - 1
    assert manifest["evidence_sha256"] == subject.sha256_file(evidence)
    assert manifest["training_git_commit"] == "f" * 40
    assert manifest["config"] == subject.FORMAL_CONFIG
    assert manifest["exp_name"] == subject.FORMAL_EXP_NAME
    assert manifest["state_step"] == subject.FORMAL_STEPS
    assert manifest["metric_count"] == subject.FORMAL_STEPS
    assert manifest["checkpoint_dir"] == str(checkpoint)
    assert len(manifest["checkpoint_metadata_sha256"]) == 64
    assert provenance["formal_training_evidence_sha256"] == subject.sha256_file(evidence)
    assert provenance["formal_training"] == manifest
    assert provenance["runtime_stage_map"]["visual_slots"]["runtime"] == "jax"
    assert provenance["runtime_stage_map"]["query_train"]["runtime"] == "torch"
    assert len(provenance["runtime_preflight_sha256"]) == 64


def test_milestone_release_snapshots_exact_prefix_and_committed_checkpoint(tmp_path):
    source_evidence = tmp_path / "live.jsonl"
    checkpoint_root = tmp_path / "checkpoints"
    checkpoint = checkpoint_root / "3"
    checkpoint.mkdir(parents=True)
    (checkpoint / subject.ORBAX_STEP_METADATA).write_text(
        json.dumps({"commit_timestamp_nsecs": 123}), encoding="utf-8"
    )
    for item in ("params", "train_state"):
        (checkpoint / item).mkdir()
        (checkpoint / item / subject.ORBAX_ITEM_METADATA).write_text("{}", encoding="utf-8")
    records = [
        _record(
            "run",
            config=subject.FORMAL_CONFIG,
            exp_name=subject.FORMAL_EXP_NAME,
            git_commit="f" * 40,
            num_train_steps=subject.FORMAL_STEPS,
            start_step=0,
        ),
        _record("params", state_step=0, milestones=["state0"], trainable_params={"sha256": "1" * 64}),
        *[
            _record("metrics", step=state_step - 1, state_step=state_step, metrics={})
            for state_step in range(1, 6)
        ],
    ]
    _write_jsonl(source_evidence, records)
    snapshot = tmp_path / "release" / "evidence_milestone_3.jsonl"
    snapshot.parent.mkdir()

    release = subject.require_milestone_release(source_evidence, checkpoint_root, 3, snapshot)

    snapshot_records = [json.loads(line) for line in snapshot.read_text(encoding="utf-8").splitlines()]
    assert release.release_scope == "milestone_exploratory"
    assert release.checkpoint_dir == checkpoint
    assert release.checkpoint_step == 3
    assert release.complete["state_step"] == 4
    assert release.evidence_sha256 == subject.sha256_file(snapshot)
    assert [record["state_step"] for record in snapshot_records if record["record"] == "metrics"] == [1, 2, 3, 4]
    assert snapshot_records[-1]["state_step"] == 4

    resumed = subject.require_milestone_release(source_evidence, checkpoint_root, 3, snapshot)
    assert resumed.evidence_sha256 == release.evidence_sha256

    snapshot.write_text("mismatched evidence\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Existing milestone evidence snapshot differs from source"):
        subject.require_milestone_release(source_evidence, checkpoint_root, 3, snapshot)
