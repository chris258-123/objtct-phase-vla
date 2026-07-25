"""Focused tests for the frozen pi0.5 feature release gates."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from openpi.training.progress_sidecar import file_sha256
from scripts import extract_object_progress_pi05_features as extractor
from scripts.extract_object_progress_pi05_features import publish_feature_summary


@pytest.mark.parametrize(
    ("visual_finite", "language_finite", "expected_status"),
    [
        (True, True, "PASS"),
        (False, True, "FAIL"),
        (True, False, "FAIL"),
        (False, False, "FAIL"),
    ],
)
def test_publish_feature_summary_requires_both_finite_gates(
    tmp_path: Path, visual_finite, language_finite, expected_status: str
) -> None:
    report_path = tmp_path / "feature_summary.json"
    visual_path = tmp_path / "visual_features.float16.npy"
    language_path = tmp_path / "language_features.float16.npy"
    visual_path.write_bytes(b"visual")
    language_path.write_bytes(b"language")
    summary = {"visual_finite": visual_finite, "language_finite": language_finite, "status": "PASS"}

    if expected_status == "PASS":
        publish_feature_summary(
            report_path,
            summary,
            visual_features_path=visual_path,
            language_features_path=language_path,
        )
    else:
        with pytest.raises(SystemExit) as exc_info:
            publish_feature_summary(
                report_path,
                summary,
                visual_features_path=visual_path,
                language_features_path=language_path,
            )
        assert exc_info.value.code == 1

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == expected_status
    assert report["visual_features_sha256"] == file_sha256(visual_path)
    assert report["language_features_sha256"] == file_sha256(language_path)


def test_rerun_invalidates_existing_pass_before_input_failure(tmp_path: Path, monkeypatch) -> None:
    output_dir = tmp_path / "features"
    output_dir.mkdir()
    summary_path = output_dir / "feature_summary.json"
    summary_path.write_text(json.dumps({"status": "PASS"}), encoding="utf-8")
    args = argparse.Namespace(
        manifest=tmp_path / "missing_manifest.json",
        proprio_dataset=tmp_path / "missing_proprio.npz",
        checkpoint=tmp_path / "checkpoint",
        output_dir=output_dir,
        batch_size=1,
        max_episodes=None,
        resume=True,
    )
    monkeypatch.setattr(extractor, "parse_args", lambda: args)

    with pytest.raises(FileNotFoundError):
        extractor.main()

    assert json.loads(summary_path.read_text(encoding="utf-8")) == {"status": "IN_PROGRESS"}


def test_fresh_run_atomically_resets_stale_progress_before_model_load(tmp_path: Path, monkeypatch) -> None:
    output_dir = tmp_path / "features"
    output_dir.mkdir()
    progress_path = output_dir / "feature_progress.json"
    progress_path.write_text(json.dumps({"completed_episodes": 99}), encoding="utf-8")
    (output_dir / "visual_features.float16.npy").write_bytes(b"stale")
    manifest_sha256 = "a" * 64
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "manifest_sha256": manifest_sha256,
                "items": [
                    {
                        "episode": "suite/0000",
                        "training_eligible": True,
                        "num_frames": 3,
                        "hdf5_path": "unused.hdf5",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    proprio_path = tmp_path / "proprio.npz"
    np.savez(
        proprio_path,
        manifest_sha256=np.asarray(manifest_sha256),
        episode_names=np.asarray(["suite/0000"]),
        episode_indices=np.asarray([0, 0, 0], dtype=np.int32),
        task_names=np.asarray(["0::task"]),
    )
    args = argparse.Namespace(
        manifest=manifest_path,
        proprio_dataset=proprio_path,
        checkpoint=tmp_path / "checkpoint",
        output_dir=output_dir,
        batch_size=1,
        max_episodes=None,
        resume=False,
    )
    monkeypatch.setattr(extractor, "parse_args", lambda: args)

    def stop_after_reset(_checkpoint: Path):
        raise RuntimeError("stop after progress reset")

    monkeypatch.setattr(extractor, "load_model", stop_after_reset)
    with pytest.raises(RuntimeError, match="stop after progress reset"):
        extractor.main()

    assert json.loads(progress_path.read_text(encoding="utf-8")) == {
        "manifest_sha256": manifest_sha256,
        "selection_sha256": hashlib.sha256(b"suite/0000").hexdigest(),
        "completed_episodes": 0,
        "completed_rows": 0,
        "total_episodes": 1,
        "total_rows": 3,
    }
