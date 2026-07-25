"""Shared orientation and causal-input contract for Object-Progress assets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

ORIENTATION = "training_horizontal_flip"
SOURCE_VIEW_NAMES = ("agentview_rgb", "eye_in_hand_rgb")
OPENPI_VIEW_NAMES = ("base_0_rgb", "left_wrist_0_rgb")
VIEW_MAPPING = dict(zip(OPENPI_VIEW_NAMES, SOURCE_VIEW_NAMES, strict=True))
FLIP_CONTRACT = {
    "applied": True,
    "axis": "horizontal",
    "views": ["base_0_rgb", "left_wrist_0_rgb"],
    "includes_history": True,
    "stage": "before_openpi_image_preprocessing",
}


def flip_rgb(images: np.ndarray) -> np.ndarray:
    """Convert native LIBERO+ frames to the OpenPI training orientation."""
    array = np.asarray(images)
    if array.ndim < 3 or array.shape[-1] != 3:
        raise ValueError(f"Expected (..., height, width, 3) RGB images, got {array.shape}")
    return np.ascontiguousarray(np.flip(array, axis=-2))


def flip_geometry(geometry: np.ndarray) -> np.ndarray:
    """Mirror normalized (cx, cy, w, h, area, score, dx, dy) geometry."""
    array = np.asarray(geometry, dtype=np.float32).copy()
    if array.shape[-1] != 8:
        raise ValueError(f"Expected geometry[..., 8], got {array.shape}")
    array[..., 0] = 1.0 - array[..., 0]
    array[..., 6] *= -1.0
    return array


def orientation_fields() -> dict[str, Any]:
    return {
        "orientation": ORIENTATION,
        "flip_contract": FLIP_CONTRACT,
        "future_frame_inputs": False,
        "source_views": list(SOURCE_VIEW_NAMES),
        "openpi_views": list(OPENPI_VIEW_NAMES),
        "view_mapping": VIEW_MAPPING,
    }


def with_orientation(payload: dict[str, Any]) -> dict[str, Any]:
    result = dict(payload)
    result.update(orientation_fields())
    return result


def validate_report(path: str | Path) -> dict[str, Any]:
    report_path = Path(path).expanduser().resolve()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise ValueError(f"Orientation report must be a JSON object: {report_path}")
    expected = orientation_fields()
    if any(report.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Orientation report violates the frozen contract: {report_path}")
    return report
