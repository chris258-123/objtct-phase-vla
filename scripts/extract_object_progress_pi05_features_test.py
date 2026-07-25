"""Focused tests for the frozen pi0.5 feature release gates."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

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
    summary = {"visual_finite": visual_finite, "language_finite": language_finite, "status": "PASS"}

    if expected_status == "PASS":
        publish_feature_summary(report_path, summary)
    else:
        with pytest.raises(SystemExit) as exc_info:
            publish_feature_summary(report_path, summary)
        assert exc_info.value.code == 1

    assert json.loads(report_path.read_text(encoding="utf-8"))["status"] == expected_status
