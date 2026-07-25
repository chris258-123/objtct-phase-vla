import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from openpi.training.object_progress_sidecar import validate_human_finalization_report
from openpi.training.progress_sidecar import load_approved_progress_manifest
from openpi.training.progress_sidecar import validate_annotation_approval_report
from scripts.build_owner_approved_progress_manifest import _file_sha256
from scripts.build_owner_approved_progress_manifest import build_owner_approved_progress_manifest


def _write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    return path


def _annotation(episode_id, *, mask, provenance, hdf5_path, include_identity=True):
    source = {
        "hdf5_path": str(hdf5_path),
        "demo_key": f"demo_{episode_id}",
        "fps": 20.0,
        "num_frames": 4,
    }
    payload = {
        "schema_version": "2.2",
        "episode_id": episode_id,
        "task_name": "fixture_task",
        "source": source,
        "plan": [
            {
                "primitive_id": "p00",
                "primitive_type": "move_to_source",
                "label": "approach",
                "phase": "approach",
                "routing_roles": ["primary"],
                "object_name": "red cube",
                "destination_name": "",
                "skill_id": 0,
            },
            {
                "primitive_id": "p01",
                "primitive_type": "goal_reached",
                "label": "complete",
                "phase": "complete",
                "routing_roles": ["primary", "goal"],
                "object_name": "red cube",
                "destination_name": "goal",
                "skill_id": 1,
            },
        ],
        "segments": [
            {
                "segment_id": 0,
                "primitive_id": "p00",
                "primitive_label": "approach",
                "phase": "approach",
                "routing_roles": ["primary"],
                "start": {"frame": 0, "source": "edge", "confidence": 1.0, "uncertainty_radius": 0},
                "end": {"frame": 2, "source": "boundary", "confidence": 1.0, "uncertainty_radius": 0},
                "confidence": 1.0,
            },
            {
                "segment_id": 1,
                "primitive_id": "p01",
                "primitive_label": "complete",
                "phase": "complete",
                "routing_roles": ["primary", "goal"],
                "start": {"frame": 2, "source": "boundary", "confidence": 1.0, "uncertainty_radius": 1},
                "end": {"frame": 4, "source": "edge", "confidence": 1.0, "uncertainty_radius": 0},
                "confidence": 1.0,
            },
        ],
        "frame_labels": {
            "primitive_ids": ["p00", "p00", "p01", "p01"],
            "phases": ["approach", "approach", "complete", "complete"],
            "routing_roles": [["primary"], ["primary"], ["primary", "goal"], ["primary", "goal"]],
            "uncertainty_mask": mask,
        },
        "quality": {"status": "review", "confidence": 0.8, "reasons": ["agent_retry_repair"]},
        "provenance": {
            **provenance,
            "request_cache_key": f"fixture_{episode_id}",
        },
    }
    if not include_identity:
        payload.pop("episode_id")
    return payload


def _fixture(tmp_path):
    base_annotation = tmp_path / "base_annotation.json"
    _write_json(base_annotation, {})
    base_rows = []
    source_root = tmp_path / "source"
    source_items = []
    provenance = {
        "pipeline_version": "phase_annotation_v2.8_strict_retry_reannotation_v1",
        "prompt_version": "provla_coarse_alignment_v1",
        "vlm_model": "doubao-seed-2-0-pro-260215",
    }
    rejected_ids = set(range(1_330, 1_443))
    hdf5_path = tmp_path / "dataset" / "suite" / "fixture_task_demo.hdf5"
    hdf5_path.parent.mkdir(parents=True)
    with h5py.File(hdf5_path, "w") as hdf5_file:
        data = hdf5_file.create_group("data")
        for episode_id in rejected_ids:
            demo = data.create_group(f"demo_{episode_id}")
            demo.create_dataset("actions", data=np.zeros((4, 7), dtype=np.float32))
            obs = demo.create_group("obs")
            obs.create_dataset("agentview_rgb", data=np.zeros((4, 1, 1, 3), dtype=np.uint8))
    for episode_id in range(1_443):
        episode = f"suite/{episode_id:04d}"
        if episode_id not in rejected_ids:
            base_rows.append(
                {
                    "suite": "suite",
                    "episode_id": episode_id,
                    "status": "accepted",
                    "training_eligible": True,
                    "final_status": "accepted",
                    "annotation": str(base_annotation),
                    "annotation_sha256": _file_sha256(base_annotation),
                }
            )
            continue
        base_output = source_root / "base" / f"episode_{episode_id:04d}.json"
        source_output = source_root / "annotations" / "suite" / f"episode_{episode_id:04d}.json"
        source_payload = _annotation(
            episode_id,
            mask=[False] * 4,
            provenance=provenance,
            hdf5_path=hdf5_path,
        )
        _write_json(
            base_output,
            {
                "episode_id": episode_id,
                "task_name": "fixture_task",
                "source": source_payload["source"],
            },
        )
        _write_json(source_output, source_payload)
        base_rows.append(
            {
                "suite": "suite",
                "episode_id": episode_id,
                "status": "rejected",
                "training_eligible": False,
                "final_status": "rejected",
                "annotation": None if episode_id == 1_330 else str(base_output),
                **({} if episode_id == 1_330 else {"annotation_sha256": _file_sha256(base_output)}),
            }
        )
        source_items.append(
            {
                "episode": episode,
                "status": "completed",
                "output": str(source_output),
                "sha256": _file_sha256(source_output),
            }
        )
    base_path = _write_json(
        tmp_path / "base.json",
        {
            "total": 1_443,
            "training_eligible": 1_330,
            "excluded": 113,
            "unresolved_review": 0,
            "episodes": base_rows,
        },
    )
    source_report = _write_json(
        tmp_path / "source_finalization_report.json",
        {
            "format": "phase_manual_annotation_finalization_report_v1",
            "total": 113,
            "counts": {"unstarted": 0, "draft": 0, "completed": 113, "excluded": 0},
            "complete": True,
            "items": source_items,
        },
    )
    return base_path, source_report


def test_owner_approval_builds_complete_release_and_normalizes_only_masks(tmp_path):
    base_path, source_report = _fixture(tmp_path)
    output_root = tmp_path / "approved_release"
    approval_report, manifest = build_owner_approved_progress_manifest(
        base_manifest_path=base_path,
        source_finalization_report_path=source_report,
        approved_at="2026-07-25T00:00:00Z",
        output_root=output_root,
    )
    approval_path = output_root / "annotation_approval_report.json"
    manifest_path = output_root / "approved_progress_manifest.json"
    assert approval_report["format"] == "phase_agent_assisted_annotation_approval_v1"
    assert approval_report["human_review_claimed"] is False
    assert manifest["training_eligible"] == 1_443
    assert manifest["excluded"] == 0
    assert "episodes" not in manifest
    assert len(manifest["items"]) == 1_443
    assert manifest["annotation_release"]["human_review_claimed"] is False
    assert validate_annotation_approval_report(approval_path) == _file_sha256(approval_path)
    _, eligible = load_approved_progress_manifest(manifest_path)
    assert len(eligible) == 1_443
    repaired = next(row for row in eligible if row["episode_id"] == 1_330)
    repaired_payload = json.loads((output_root / "annotations" / "suite" / "episode_1330.json").read_text())
    assert repaired_payload["frame_labels"]["uncertainty_mask"] == [False, True, True, True]
    assert repaired_payload["provenance"]["vlm_model"] == "doubao-seed-2-0-pro-260215"
    assert repaired["annotation_approval_decision"] == "approved"
    with pytest.raises(ValueError, match="path identity"):
        validate_human_finalization_report(source_report)
    with pytest.raises(ValueError, match="replace"):
        build_owner_approved_progress_manifest(
            base_manifest_path=base_path,
            source_finalization_report_path=source_report,
            approved_at="2026-07-25T00:00:00Z",
            output_root=output_root,
        )


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "reordered"])
def test_approval_report_rejects_missing_duplicate_or_reordered_items(tmp_path, mutation):
    base_path, source_report = _fixture(tmp_path)
    output_root = tmp_path / "approved_release"
    build_owner_approved_progress_manifest(
        base_manifest_path=base_path,
        source_finalization_report_path=source_report,
        approved_at="2026-07-25T00:00:00Z",
        output_root=output_root,
    )
    report = json.loads((output_root / "annotation_approval_report.json").read_text())
    if mutation == "missing":
        report["items"].pop()
    elif mutation == "duplicate":
        report["items"][1]["episode"] = report["items"][0]["episode"]
    else:
        report["items"][0], report["items"][1] = report["items"][1], report["items"][0]
    mutated_path = tmp_path / f"{mutation}.json"
    _write_json(mutated_path, report)
    with pytest.raises(ValueError, match="exactly 113|duplicated|reordered"):
        validate_annotation_approval_report(mutated_path)


def test_approved_manifest_rejects_reordered_episode_rows(tmp_path):
    base_path, source_report = _fixture(tmp_path)
    output_root = tmp_path / "approved_release"
    build_owner_approved_progress_manifest(
        base_manifest_path=base_path,
        source_finalization_report_path=source_report,
        approved_at="2026-07-25T00:00:00Z",
        output_root=output_root,
    )
    manifest = json.loads((output_root / "approved_progress_manifest.json").read_text())
    manifest["items"][0], manifest["items"][1] = manifest["items"][1], manifest["items"][0]
    mutated_path = tmp_path / "reordered_manifest.json"
    _write_json(mutated_path, manifest)
    with pytest.raises(ValueError, match="reordered"):
        load_approved_progress_manifest(mutated_path)


def test_null_base_annotation_still_rejects_tampered_source_suite(tmp_path):
    base_path, source_report = _fixture(tmp_path)
    report = json.loads(source_report.read_text())
    source_path = Path(report["items"][0]["output"])
    source = json.loads(source_path.read_text())
    source["source"]["hdf5_path"] = str((tmp_path / "dataset" / "other" / "fixture.hdf5").resolve())
    _write_json(source_path, source)
    report["items"][0]["sha256"] = _file_sha256(source_path)
    _write_json(source_report, report)
    with pytest.raises(ValueError, match="source suite identity"):
        build_owner_approved_progress_manifest(
            base_manifest_path=base_path,
            source_finalization_report_path=source_report,
            approved_at="2026-07-25T00:00:00Z",
            output_root=tmp_path / "tampered",
        )
