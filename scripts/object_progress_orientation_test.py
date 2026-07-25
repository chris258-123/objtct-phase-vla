"""Focused tests for the canonical Object-Progress orientation contract."""

from __future__ import annotations

import json

import numpy as np
from object_progress_orientation import FLIP_CONTRACT
from object_progress_orientation import OPENPI_VIEW_NAMES
from object_progress_orientation import ORIENTATION
from object_progress_orientation import SOURCE_VIEW_NAMES
from object_progress_orientation import VIEW_MAPPING
from object_progress_orientation import flip_geometry
from object_progress_orientation import flip_rgb
from object_progress_orientation import orientation_fields
from object_progress_orientation import validate_report
from object_progress_orientation import with_orientation
import pytest


def test_flip_rgb_mirrors_width_axis_and_returns_contiguous() -> None:
    images = np.arange(2 * 2 * 3 * 3, dtype=np.uint8).reshape(2, 2, 3, 3)
    flipped = flip_rgb(images)
    np.testing.assert_array_equal(flipped, images[..., ::-1, :])
    assert flipped.flags.c_contiguous


def test_flip_geometry_mirrors_center_and_velocity_only() -> None:
    geometry = np.asarray([[0.2, 0.3, 0.4, 0.5, 0.2, 0.9, 0.1, -0.2]], dtype=np.float32)
    flipped = flip_geometry(geometry)
    np.testing.assert_allclose(flipped, [[0.8, 0.3, 0.4, 0.5, 0.2, 0.9, -0.1, -0.2]])
    np.testing.assert_allclose(geometry, [[0.2, 0.3, 0.4, 0.5, 0.2, 0.9, 0.1, -0.2]])


def test_orientation_report_is_top_level_and_exact(tmp_path) -> None:
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps(with_orientation({"status": "PASS"})), encoding="utf-8")
    assert validate_report(report_path)["orientation"] == ORIENTATION
    assert validate_report(report_path)["flip_contract"] == FLIP_CONTRACT
    assert validate_report(report_path)["future_frame_inputs"] is False


def test_orientation_report_rejects_nested_only_contract(tmp_path) -> None:
    report_path = tmp_path / "report.json"
    report_path.write_text(
        json.dumps({"status": "PASS", "image_orientation": orientation_fields()}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="frozen contract"):
        validate_report(report_path)


def test_orientation_contract_binds_source_to_openpi_view_mapping() -> None:
    assert SOURCE_VIEW_NAMES == ("agentview_rgb", "eye_in_hand_rgb")
    assert OPENPI_VIEW_NAMES == ("base_0_rgb", "left_wrist_0_rgb")
    assert VIEW_MAPPING == {
        "base_0_rgb": "agentview_rgb",
        "left_wrist_0_rgb": "eye_in_hand_rgb",
    }
    fields = orientation_fields()
    assert fields["source_views"] == list(SOURCE_VIEW_NAMES)
    assert fields["openpi_views"] == list(OPENPI_VIEW_NAMES)
    assert fields["view_mapping"] == VIEW_MAPPING
