import json
from pathlib import Path

import pytest

from openpi.training.progress_sidecar import file_sha256
from scripts import build_owner_approved_training_manifest as builder


def _write_json(path: Path, payload: dict) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _episode(tmp_path: Path, episode_id: int) -> dict:
    hdf5_path = tmp_path / f"fixture_task_{episode_id}.hdf5"
    hdf5_path.touch()
    annotation_path = tmp_path / f"annotation_{episode_id}.json"
    _write_json(
        annotation_path,
        {
            "episode_id": episode_id,
            "task_name": "fixture_task",
            "source": {
                "hdf5_path": str(hdf5_path),
                "demo_key": f"demo_{episode_id}",
                "fps": 20.0,
                "num_frames": 4,
            },
            "frame_labels": {
                "phases": ["approach", "approach", "manipulate", "complete"],
                "uncertainty_mask": [False, True, False, False],
            },
            "provenance": {"pipeline_version": "fixture"},
        },
    )
    return {
        "suite": "suite",
        "episode_id": episode_id,
        "annotation": str(annotation_path),
        "annotation_sha256": file_sha256(annotation_path),
        "training_eligible": True,
        "final_status": "accepted",
    }


def test_expanded_manifest_binds_assets_to_the_approved_release(tmp_path, monkeypatch):
    approved_path = _write_json(tmp_path / "approved.json", {"format_version": "approved_progress_manifest_v2"})
    episodes = [_episode(tmp_path, episode_id) for episode_id in range(3)]
    approved = {
        "release_id": "full_remaining_113_agent_assisted_v1",
        "scope": "full_remaining_1443_owner_approved_agent_assisted_v1",
        "source_base_manifest": "/tmp/base.json",
        "source_base_manifest_sha256": "b" * 64,
        "annotation_approval_report": "/tmp/approval.json",
        "annotation_approval_report_sha256": "a" * 64,
        "annotation_release": {"human_review_claimed": False},
    }
    monkeypatch.setattr(builder, "load_approved_progress_manifest", lambda _: (approved, episodes))

    output_path = tmp_path / "training_manifest.json"
    manifest = builder.build_owner_approved_training_manifest(
        approved_manifest_path=approved_path,
        output_path=output_path,
        split_seed=42,
    )

    assert manifest["format_version"] == builder.FORMAT_VERSION
    assert manifest["approved_manifest_sha256"] == file_sha256(approved_path)
    assert manifest["manifest_sha256"] != file_sha256(approved_path)
    assert manifest["counts"]["splits"] == {"train": 1, "val": 1, "test": 1}
    assert all(item["annotation_path"] == item["annotation"] for item in manifest["items"])
    assert all(item["num_frames"] == 4 for item in manifest["items"])
    assert all(item["uncertain_frames"] == 1 for item in manifest["items"])


def test_expanded_manifest_refuses_to_replace_an_existing_file(tmp_path, monkeypatch):
    approved_path = _write_json(tmp_path / "approved.json", {})
    monkeypatch.setattr(builder, "load_approved_progress_manifest", lambda _: ({}, []))
    output_path = _write_json(tmp_path / "training_manifest.json", {})
    with pytest.raises(FileExistsError, match="replace"):
        builder.build_owner_approved_training_manifest(
            approved_manifest_path=approved_path,
            output_path=output_path,
        )
