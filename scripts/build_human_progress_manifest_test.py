import hashlib
import json

import pytest

from scripts import build_human_progress_manifest as build


def _write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _annotation(source, *, human):
    return {
        "schema_version": "2.2",
        "episode_id": 2,
        "task_name": "fixture_task",
        "source": source,
        "plan": [
            {
                "primitive_id": "p00",
                "primitive_type": "move_to_source",
                "label": "move to object",
                "phase": "approach",
                "routing_roles": ["primary"],
                "object_name": "object",
                "destination_name": "goal",
                "skill_id": 0,
            },
            {
                "primitive_id": "p01",
                "primitive_type": "goal_reached",
                "label": "finish",
                "phase": "complete",
                "routing_roles": ["primary", "goal"],
                "object_name": "object",
                "destination_name": "goal",
                "skill_id": 0,
            },
        ],
        "segments": [
            {
                "segment_id": 0,
                "primitive_id": "p00",
                "primitive_label": "move to object",
                "phase": "approach",
                "routing_roles": ["primary"],
                "start": {
                    "frame": 0,
                    "source": "episode_edge",
                    "confidence": 1.0,
                    "uncertainty_radius": 0,
                },
                "end": {
                    "frame": 2,
                    "source": "human_review",
                    "confidence": 1.0,
                    "uncertainty_radius": 1,
                },
                "confidence": 1.0,
            },
            {
                "segment_id": 1,
                "primitive_id": "p01",
                "primitive_label": "finish",
                "phase": "complete",
                "routing_roles": ["primary", "goal"],
                "start": {
                    "frame": 2,
                    "source": "human_review",
                    "confidence": 1.0,
                    "uncertainty_radius": 1,
                },
                "end": {
                    "frame": 4,
                    "source": "episode_edge",
                    "confidence": 1.0,
                    "uncertainty_radius": 0,
                },
                "confidence": 1.0,
            },
        ],
        "frame_labels": {
            "primitive_ids": ["p00", "p00", "p01", "p01"],
            "phases": ["approach", "approach", "complete", "complete"],
            "routing_roles": [["primary"], ["primary"], ["primary", "goal"], ["primary", "goal"]],
            "uncertainty_mask": [False, True, True, True],
        },
        "quality": {
            "status": "review" if human else "rejected",
            "confidence": 1.0,
            "reasons": ["human_from_scratch:reviewer"] if human else ["automatic_rejection"],
        },
        "provenance": {
            "pipeline_version": "phase_manual_annotation_113_v1" if human else "automatic_fixture",
            "prompt_version": "human_from_scratch_v1" if human else "automatic_fixture",
            "vlm_model": "none_human_only" if human else "automatic_fixture",
            "request_cache_key": "fixture",
        },
    }


def _fixture(tmp_path, monkeypatch, *, status):
    monkeypatch.setattr(build, "EXPECTED_TOTAL", 2)
    monkeypatch.setattr(build, "EXPECTED_BASE_ACCEPTED", 1)
    monkeypatch.setattr(build, "EXPECTED_HUMAN_ITEMS", 1)
    source = {
        "hdf5_path": str((tmp_path / "dataset" / "suite" / "fixture.hdf5").resolve()),
        "demo_key": "demo_2",
        "fps": 10.0,
        "num_frames": 4,
    }
    accepted_annotation = _write_json(tmp_path / "accepted.json", {})
    rejected_annotation = _write_json(tmp_path / "rejected.json", _annotation(source, human=False))
    review_root = tmp_path / "review"
    _write_json(review_root / "annotations" / "suite" / "episode_0002.json", _annotation(source, human=False))
    _write_json(
        review_root / "review_index.json",
        {
            "expected": 1,
            "ready": 1,
            "cases": [{"episode": "suite/0002"}],
        },
    )
    base_path = _write_json(
        tmp_path / "base.json",
        {
            "total": 2,
            "training_eligible": 1,
            "excluded": 1,
            "unresolved_review": 0,
            "quality_counts": {"accepted": 1, "rejected": 1},
            "episodes": [
                {
                    "suite": "suite",
                    "episode_id": 1,
                    "status": "accepted",
                    "training_eligible": True,
                    "annotation": str(accepted_annotation.resolve()),
                    "reasons": [],
                    "automatic_status": "accepted",
                    "final_status": "accepted",
                },
                {
                    "suite": "suite",
                    "episode_id": 2,
                    "status": "rejected",
                    "training_eligible": False,
                    "annotation": str(rejected_annotation.resolve()),
                    "reasons": ["automatic_rejection"],
                    "automatic_status": "rejected",
                    "final_status": "rejected",
                },
            ],
        },
    )
    if status == "completed":
        output = _write_json(tmp_path / "human.json", _annotation(source, human=True))
    else:
        output = _write_json(
            tmp_path / "excluded.json",
            {
                "format": "phase_manual_exclusion_v1",
                "episode": "suite/0002",
                "source": source,
                "reviewer": "reviewer",
                "reason": "camera stream is unusable",
                "draft_revision": 3,
                "submitted_at": "2026-07-23T00:00:00+00:00",
            },
        )
    report_path = _write_json(
        tmp_path / "finalization_report.json",
        {
            "format": "phase_manual_annotation_finalization_report_v1",
            "updated_at": "2026-07-23T00:00:00+00:00",
            "total": 1,
            "counts": {
                "unstarted": 0,
                "draft": 0,
                "completed": int(status == "completed"),
                "excluded": int(status == "excluded"),
            },
            "complete": True,
            "items": [
                {
                    "episode": "suite/0002",
                    "status": status,
                    "output": str(output.resolve()),
                    "sha256": _sha256(output),
                }
            ],
        },
    )
    return base_path, report_path, review_root


@pytest.mark.parametrize(
    ("status", "eligible", "excluded"),
    [("completed", 2, 0), ("excluded", 1, 1)],
)
def test_build_human_manifest_uses_dynamic_final_counts(tmp_path, monkeypatch, status, eligible, excluded):
    base_path, report_path, review_root = _fixture(tmp_path, monkeypatch, status=status)
    output_path = tmp_path / "human_final_manifest.json"
    manifest = build.build_human_progress_manifest(
        base_manifest_path=base_path,
        finalization_report_path=report_path,
        review_root=review_root,
        output_path=output_path,
    )
    assert manifest["training_eligible"] == eligible
    assert manifest["excluded"] == excluded
    assert manifest["human_finalization_report_sha256"] == _sha256(report_path)
    human_row = next(row for row in manifest["episodes"] if row["episode_id"] == 2)
    assert human_row["training_eligible"] is (status == "completed")
    if status == "completed":
        assert human_row["final_status"] == "accepted"
        assert human_row["annotation_sha256"] == human_row["human_finalization_output_sha256"]
    else:
        assert human_row["final_status"] == "excluded"
        assert human_row["exclusion_reason"] == "camera stream is unusable"


def test_build_human_manifest_rejects_non_rejected_report_identity(tmp_path, monkeypatch):
    base_path, report_path, review_root = _fixture(tmp_path, monkeypatch, status="completed")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["items"][0]["episode"] = "suite/0001"
    _write_json(report_path, report)
    with pytest.raises(build.ManifestValidationError, match="identity set differs"):
        build.build_human_progress_manifest(
            base_manifest_path=base_path,
            finalization_report_path=report_path,
            review_root=review_root,
            output_path=tmp_path / "output.json",
        )
