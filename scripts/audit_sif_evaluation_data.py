#!/usr/bin/env python3
"""Audit canonical LIBERO+ evaluation geometry and SIF capacity without mutating inputs."""

import argparse
from collections.abc import Iterable
import hashlib
import json
import pathlib
import subprocess
from typing import Any

import h5py
import numpy as np
import torch
from torch.nn import functional as nn_functional

from openpi.training import evidence
from openpi.training.libero_plus import LiberoPlusIndex
from openpi.training.libero_plus import LiberoPlusIndexEntry
from openpi.training.libero_plus import LiberoPlusSplitManifest

AUDIT_SCHEMA = "openpi.sif-evaluation-data-audit-v1"
SIDECAR_SCHEMA = "openpi.sif-evaluation-data-audit-sha256-v1"
AUDIT_VERSION = 1
EXPECTED_WINDOWS = 512
HISTORY_FRAMES = 3
VIEWS = (
    ("base_0_rgb", "exo", "agentview_seg", "exo_boxes"),
    ("left_wrist_0_rgb", "ego", "eye_in_hand_seg", "ego_boxes"),
)
CANDIDATE_CAPACITIES = (16, 24, 32)
ACTION_SLOT_CAPACITY = 8
FIELD_SIZE = 16
COCO_REFERENCE_SIZE = 256
COCO_SMALL_AREA = 32**2
COCO_MEDIUM_AREA = 96**2
COORDINATES = ("x", "y", "w", "h")
CONVENTIONS = ("xywh", "yxhw", "center_xywh_to_top_left")
CANONICAL_INDEX_SHA256 = "1aeed04a1926d8bc3b29e2a181f76594e224a80b4299cb34c75c936ffc2b0698"
CANONICAL_INDEX_SOURCE_FINGERPRINT = "d9c4bfaa8db82788f98c80108b957c32867654638a32bd126ea774bbffc1df67"
CANONICAL_MANIFEST_SHA256 = "d285b24683760f51b0887afb8870c2c7b6f3578b6387bdd704f6b8fda53d5f78"
CANONICAL_MANIFEST_FINGERPRINT = "fa91f0cff76fde4247f2a63a919f731900b4f747e4240128e8a761d7c220a10f"
CANONICAL_EVALUATION_FINGERPRINT = "d5acbfca866ff1d713ce544f044394d3ece63e19db41c45fd28abb924eac9c73"
_SCRIPT_PATH = pathlib.Path(__file__).resolve()
_REPO_ROOT = _SCRIPT_PATH.parent.parent


def file_sha256(path: str | pathlib.Path) -> str:
    digest = hashlib.sha256()
    with pathlib.Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ordered_sample_id_sha256(sample_ids: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(sample_ids).encode("utf-8")).hexdigest()


def canonical_identity() -> dict[str, str]:
    return {
        "index_sha256": CANONICAL_INDEX_SHA256,
        "index_source_fingerprint": CANONICAL_INDEX_SOURCE_FINGERPRINT,
        "manifest_sha256": CANONICAL_MANIFEST_SHA256,
        "manifest_fingerprint": CANONICAL_MANIFEST_FINGERPRINT,
        "evaluation_fingerprint": CANONICAL_EVALUATION_FINGERPRINT,
    }


def _require_expected_identity(observed: dict[str, str], expected: dict[str, str]) -> None:
    if observed != expected:
        mismatches = {
            name: {"expected": expected.get(name), "observed": observed.get(name)}
            for name in sorted(set(expected) | set(observed))
            if expected.get(name) != observed.get(name)
        }
        raise ValueError(f"Canonical LIBERO+ identity mismatch: {mismatches}")


def tight_xywh(segmentation: np.ndarray, object_id: int) -> list[float]:
    mask = np.asarray(segmentation) == object_id
    rows, columns = np.nonzero(mask)
    if rows.size == 0:
        raise ValueError(f"Object ID {object_id} has no segmentation pixels")
    height, width = mask.shape
    xmin = int(columns.min())
    xmax = int(columns.max())
    ymin = int(rows.min())
    ymax = int(rows.max())
    return [
        xmin / width,
        ymin / height,
        (xmax - xmin + 1) / width,
        (ymax - ymin + 1) / height,
    ]


def resize_instance_partition(
    segmentation: np.ndarray,
    annotated_ids: Iterable[int],
    *,
    field_size: int = FIELD_SIZE,
) -> tuple[torch.Tensor, tuple[int, ...]]:
    segmentation = _segmentation_array(segmentation, "segmentation")
    object_ids = tuple(sorted({int(object_id) for object_id in annotated_ids}))
    channels = [~np.isin(segmentation, object_ids)]
    channels.extend(segmentation == object_id for object_id in object_ids)
    one_hot = torch.from_numpy(np.stack(channels).astype(np.float64, copy=False)).unsqueeze(0)
    field = nn_functional.interpolate(
        one_hot,
        size=(field_size, field_size),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )[0]
    if not bool(torch.isfinite(field).all()):
        raise ValueError("Resized instance field contains a non-finite value")
    partition_error = torch.max(torch.abs(torch.sum(field, dim=0) - 1.0)).item()
    if partition_error > 1e-10:
        raise ValueError(f"Resized instance channels do not partition the field: max error {partition_error}")
    return field, object_ids


def _field_statistics(field: torch.Tensor) -> dict[str, float]:
    if field.ndim != 3 or field.shape[1:] != (FIELD_SIZE, FIELD_SIZE):
        raise ValueError(
            f"Instance field must have shape [channels,{FIELD_SIZE},{FIELD_SIZE}], got {tuple(field.shape)}"
        )
    partition_max_error = torch.max(torch.abs(torch.sum(field, dim=0) - 1.0))
    background_fraction = torch.mean(field[0])
    foreground_fraction = torch.mean(torch.sum(field[1:], dim=0))
    positive = field > 0.0
    entropy_terms = torch.zeros_like(field)
    entropy_terms[positive] = -field[positive] * torch.log(field[positive])
    mean_categorical_entropy = torch.mean(torch.sum(entropy_terms, dim=0))
    statistics = {
        "partition_max_error": float(partition_max_error.item()),
        "background_mass_fraction": float(background_fraction.item()),
        "foreground_mass_fraction": float(foreground_fraction.item()),
        "mean_categorical_entropy": float(mean_categorical_entropy.item()),
    }
    if not all(np.isfinite(value) for value in statistics.values()):
        raise ValueError(f"Instance field statistics contain a non-finite value: {statistics}")
    if statistics["partition_max_error"] > 1e-10:
        raise ValueError(f"Instance field partition error exceeds tolerance: {statistics}")
    if abs(statistics["background_mass_fraction"] + statistics["foreground_mass_fraction"] - 1.0) > 1e-10:
        raise ValueError(f"Instance field foreground/background mass does not sum to one: {statistics}")
    return statistics


def _exclusive_cumprod_left(values: torch.Tensor) -> torch.Tensor:
    return torch.cat((torch.ones(1, dtype=values.dtype, device=values.device), torch.cumprod(values[:-1], dim=0)))


def _boundary_expectations(presence: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    survival = 1.0 - presence
    left_mass = presence * _exclusive_cumprod_left(survival)
    right_mass = presence * torch.flip(_exclusive_cumprod_left(torch.flip(survival, dims=(0,))), dims=(0,))
    left_total = torch.sum(left_mass)
    right_total = torch.sum(right_mass)
    if left_total.detach().item() <= 0.0 or right_total.detach().item() <= 0.0:
        raise ValueError("Soft boundary field has zero conditional mass")
    size = presence.shape[0]
    left_edges = torch.arange(size, dtype=presence.dtype, device=presence.device) / size
    right_edges = (torch.arange(size, dtype=presence.dtype, device=presence.device) + 1.0) / size
    left = torch.sum((left_mass / left_total) * left_edges)
    right = torch.sum((right_mass / right_total) * right_edges)
    return left, right


def soft_boundary_box(probability: torch.Tensor) -> torch.Tensor:
    """Return differentiable top-left ``xywh`` from one 2-D object probability field."""
    if probability.ndim != 2 or probability.shape[0] != probability.shape[1]:
        raise ValueError(f"Probability field must be square and 2-D, got {tuple(probability.shape)}")
    if not bool(torch.isfinite(probability).all()):
        raise ValueError("Probability field contains a non-finite value")
    minimum = probability.detach().min().item()
    maximum = probability.detach().max().item()
    if minimum < 0.0 or maximum > 1.0:
        raise ValueError(f"Probability field must stay in [0, 1], got [{minimum}, {maximum}]")
    column_presence = 1.0 - torch.prod(1.0 - probability, dim=0)
    row_presence = 1.0 - torch.prod(1.0 - probability, dim=1)
    left, right = _boundary_expectations(column_presence)
    top, bottom = _boundary_expectations(row_presence)
    box = torch.stack((left, top, right - left, bottom - top))
    if not bool(torch.isfinite(box).all()):
        raise ValueError("Soft boundary operator produced a non-finite box")
    return box


def _segmentation_array(value: Any, field: str) -> np.ndarray:
    segmentation = np.asarray(value)
    if segmentation.ndim != 2:
        raise ValueError(f"{field} must be a 2-D instance-ID image, got {segmentation.shape}")
    if not np.all(np.isfinite(segmentation)):
        raise ValueError(f"{field} contains a non-finite ID")
    if not np.all(segmentation == np.rint(segmentation)):
        raise ValueError(f"{field} contains a non-integral ID")
    segmentation = segmentation.astype(np.int64, copy=False)
    if np.any(segmentation < 0):
        raise ValueError(f"{field} contains a negative ID")
    return segmentation


def _parse_annotation(annotation: Any, field: str) -> dict[int, dict[str, Any]]:
    if not isinstance(annotation, dict):
        raise ValueError(f"{field} must be an object-name mapping")
    by_id: dict[int, dict[str, Any]] = {}
    for name in sorted(annotation):
        value = annotation[name]
        if not isinstance(name, str) or not isinstance(value, list | tuple) or len(value) != 2:
            raise ValueError(f"Malformed metadata annotation at {field}.{name}: {value!r}")
        object_id, raw_box = value
        if isinstance(object_id, bool) or not isinstance(object_id, int) or object_id <= 0:
            raise ValueError(f"{field}.{name} has invalid positive integer object ID {object_id!r}")
        box = np.asarray(raw_box, dtype=np.float64)
        if box.shape != (4,) or not np.all(np.isfinite(box)):
            raise ValueError(f"{field}.{name} has a non-finite or malformed 4-D box")
        if object_id in by_id:
            raise ValueError(
                f"Ambiguous duplicate metadata object ID {object_id} at {field}: "
                f"{by_id[object_id]['name']!r} and {name!r}"
            )
        by_id[object_id] = {"object_id": object_id, "name": name, "metadata_raw": box.tolist()}
    return by_id


def _metadata_candidates(raw_box: list[float]) -> dict[str, list[float]]:
    first, second, third, fourth = raw_box
    return {
        "xywh": [first, second, third, fourth],
        "yxhw": [second, first, fourth, third],
        "center_xywh_to_top_left": [first - third / 2.0, second - fourth / 2.0, third, fourth],
    }


def _canvas_invalid_reasons(raw_box: list[float]) -> list[str]:
    x, y, width, height = raw_box
    reasons = []
    if width <= 0.0 or height <= 0.0:
        reasons.append("nonpositive_extent")
    if x < 0.0 or y < 0.0 or x + width > 1.0 or y + height > 1.0:
        reasons.append("outside_normalized_canvas")
    return reasons


def _absolute_error(first: Iterable[float], second: Iterable[float]) -> list[float]:
    error = np.abs(np.asarray(tuple(first), dtype=np.float64) - np.asarray(tuple(second), dtype=np.float64))
    if error.shape != (4,) or not np.all(np.isfinite(error)):
        raise ValueError("Box comparison produced a non-finite or malformed error")
    return error.tolist()


def _aligned_giou(first: Iterable[float], second: Iterable[float]) -> float | None:
    first_box = np.asarray(tuple(first), dtype=np.float64)
    second_box = np.asarray(tuple(second), dtype=np.float64)
    if first_box.shape != (4,) or second_box.shape != (4,):
        raise ValueError("Aligned GIoU requires two 4-D xywh boxes")
    if not np.all(np.isfinite(first_box)) or not np.all(np.isfinite(second_box)):
        raise ValueError("Aligned GIoU received a non-finite box")
    if np.any(first_box[2:] <= 0.0) or np.any(second_box[2:] <= 0.0):
        return None

    first_min = first_box[:2]
    first_max = first_min + first_box[2:]
    second_min = second_box[:2]
    second_max = second_min + second_box[2:]
    intersection_extent = np.maximum(np.minimum(first_max, second_max) - np.maximum(first_min, second_min), 0.0)
    intersection = float(np.prod(intersection_extent))
    union = float(np.prod(first_box[2:]) + np.prod(second_box[2:]) - intersection)
    enclosing_extent = np.maximum(first_max, second_max) - np.minimum(first_min, second_min)
    enclosing = float(np.prod(enclosing_extent))
    giou = intersection / union - (enclosing - union) / enclosing
    if not np.isfinite(giou):
        raise ValueError("Aligned GIoU produced a non-finite value")
    return float(giou)


def _coco_size_bucket(metadata_xywh: Iterable[float]) -> str | None:
    box = np.asarray(tuple(metadata_xywh), dtype=np.float64)
    if box.shape != (4,) or not np.all(np.isfinite(box)):
        raise ValueError("COCO size bucketing requires a finite 4-D xywh box")
    if np.any(box[2:] <= 0.0):
        return None
    area = float(box[2] * COCO_REFERENCE_SIZE * box[3] * COCO_REFERENCE_SIZE)
    if area < COCO_SMALL_AREA:
        return "small"
    if area < COCO_MEDIUM_AREA:
        return "medium"
    return "large"


def _scalar_summary(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "mean": None, "median": None, "p95": None, "min": None, "max": None}
    array = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError("Scalar summary received a non-finite value")
    return {
        "count": len(values),
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "p95": float(np.percentile(array, 95)),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
    }


def _error_summary(errors: list[list[float]]) -> dict[str, Any]:
    if not errors:
        return {
            "count": 0,
            "mean_abs": None,
            "median_per_box": None,
            "p95_per_box": None,
            "mean_by_coord": [None, None, None, None],
        }
    array = np.asarray(errors, dtype=np.float64)
    per_box = np.mean(array, axis=1)
    return {
        "count": int(array.shape[0]),
        "mean_abs": float(np.mean(array)),
        "median_per_box": float(np.median(per_box)),
        "p95_per_box": float(np.percentile(per_box, 95)),
        "mean_by_coord": [float(value) for value in np.mean(array, axis=0)],
    }


def _bucket_geometry_summary(box_pairs: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        bucket: {
            "count": len(bucket_pairs),
            "soft_boundary_to_metadata_xywh": _error_summary(
                [pair["errors"]["soft_boundary_to_metadata_xywh"] for pair in bucket_pairs]
            ),
            "soft_boundary_to_metadata_xywh_aligned_giou": _scalar_summary(
                [
                    pair["aligned_giou"]["soft_boundary_to_metadata_xywh"]
                    for pair in bucket_pairs
                    if pair["aligned_giou"]["soft_boundary_to_metadata_xywh"] is not None
                ]
            ),
        }
        for bucket in ("small", "medium", "large")
        for bucket_pairs in [[pair for pair in box_pairs if pair["coco_256_area_bucket"] == bucket]]
    }


def _geometry_summary(box_pairs: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "coordinates": list(COORDINATES),
        "tight_to_metadata": {
            convention: _error_summary([pair["errors"]["tight_to_metadata"][convention] for pair in box_pairs])
            for convention in CONVENTIONS
        },
        "soft_boundary_to_metadata_xywh": _error_summary(
            [pair["errors"]["soft_boundary_to_metadata_xywh"] for pair in box_pairs]
        ),
        "soft_boundary_to_metadata_xywh_aligned_giou": _scalar_summary(
            [
                pair["aligned_giou"]["soft_boundary_to_metadata_xywh"]
                for pair in box_pairs
                if pair["aligned_giou"]["soft_boundary_to_metadata_xywh"] is not None
            ]
        ),
        "soft_boundary_to_tight": _error_summary([pair["errors"]["soft_boundary_to_tight"] for pair in box_pairs]),
        "coco_256_area_buckets": _bucket_geometry_summary(box_pairs),
        "invalid_metadata_extent_count": sum(pair["coco_256_area_bucket"] is None for pair in box_pairs),
    }


def _candidate_capacity(count: int) -> int | None:
    return next((capacity for capacity in CANDIDATE_CAPACITIES if count <= capacity), None)


def _capacity_summary(counts: list[int]) -> dict[str, Any]:
    if not counts:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "max": None,
            "thresholds": {},
            "selected_candidate_k": {"16": 0, "24": 0, "32": 0, "none": 0},
            "selected_k": None,
        }
    selected = {"16": 0, "24": 0, "32": 0, "none": 0}
    for count in counts:
        candidate = _candidate_capacity(count)
        selected["none" if candidate is None else str(candidate)] += 1
    return {
        "count": len(counts),
        "mean": float(np.mean(counts)),
        "median": float(np.median(counts)),
        "max": max(counts),
        "thresholds": {
            str(capacity): {
                "covered": sum(count <= capacity for count in counts),
                "overflow": sum(count > capacity for count in counts),
                "exact": sum(count == capacity for count in counts),
                "coverage": sum(count <= capacity for count in counts) / len(counts),
            }
            for capacity in CANDIDATE_CAPACITIES
        },
        "selected_candidate_k": selected,
        "selected_k": next((capacity for capacity in CANDIDATE_CAPACITIES if max(counts) <= capacity), None),
    }


def _fixed_capacity_summary(counts: list[int], capacity: int) -> dict[str, Any]:
    if not counts:
        return {
            "capacity": capacity,
            "count": 0,
            "covered": 0,
            "overflow": 0,
            "exact": 0,
            "coverage": None,
            "max": None,
        }
    return {
        "capacity": capacity,
        "count": len(counts),
        "covered": sum(count <= capacity for count in counts),
        "overflow": sum(count > capacity for count in counts),
        "exact": sum(count == capacity for count in counts),
        "coverage": sum(count <= capacity for count in counts) / len(counts),
        "max": max(counts),
    }


def _field_summary(frame_views: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "partition_max_error": _scalar_summary(
            [record["field_statistics"]["partition_max_error"] for record in frame_views]
        ),
        "background_mass_fraction": _scalar_summary(
            [record["field_statistics"]["background_mass_fraction"] for record in frame_views]
        ),
        "foreground_mass_fraction": _scalar_summary(
            [record["field_statistics"]["foreground_mass_fraction"] for record in frame_views]
        ),
        "mean_categorical_entropy": _scalar_summary(
            [record["field_statistics"]["mean_categorical_entropy"] for record in frame_views]
        ),
    }


def _group_summary(
    windows: list[dict[str, Any]],
    frame_views: list[dict[str, Any]],
    box_pairs: list[dict[str, Any]],
    metadata_without_mask: list[dict[str, Any]],
    segmentation_orphans: list[dict[str, Any]],
    canvas_invalid: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "windows": len(windows),
        "frame_views": len(frame_views),
        "valid_same_id_box_mask_pairs": len(box_pairs),
        "metadata_without_mask": len(metadata_without_mask),
        "segmentation_orphans": len(segmentation_orphans),
        "metadata_canvas_invalid": len(canvas_invalid),
        "selected_perception_k": _capacity_summary([record["raw_annotation_union_count"] for record in windows])[
            "selected_k"
        ],
        "capacity": {
            "window_raw_annotation_union": _capacity_summary(
                [record["raw_annotation_union_count"] for record in windows]
            ),
            "window_joined_mask_union": _capacity_summary([record["joined_mask_union_count"] for record in windows]),
            "frame_view_raw_annotations": _capacity_summary([record["raw_annotation_count"] for record in frame_views]),
            "frame_view_joined_masks": _capacity_summary([record["joined_mask_count"] for record in frame_views]),
            "window_raw_task_relevant_union_kact8": _fixed_capacity_summary(
                [record["raw_task_relevant_union_count"] for record in windows], ACTION_SLOT_CAPACITY
            ),
            "window_joined_task_relevant_union_kact8": _fixed_capacity_summary(
                [record["joined_task_relevant_union_count"] for record in windows], ACTION_SLOT_CAPACITY
            ),
        },
        "field_statistics": _field_summary(frame_views),
        "geometry": _geometry_summary(box_pairs),
    }


def _sample_id(entry: LiberoPlusIndexEntry) -> str:
    return f"{entry.suite}/{entry.task}/{entry.demo}/{entry.frame}"


def _records_for_group(records: list[dict[str, Any]], suite: str, task: str | None = None) -> list[dict[str, Any]]:
    return [record for record in records if record["suite"] == suite and (task is None or record["task"] == task)]


def _audit_group(
    suite: str,
    task: str | None,
    windows: list[dict[str, Any]],
    frame_views: list[dict[str, Any]],
    box_pairs: list[dict[str, Any]],
    metadata_without_mask: list[dict[str, Any]],
    segmentation_orphans: list[dict[str, Any]],
    canvas_invalid: list[dict[str, Any]],
) -> dict[str, Any]:
    return _group_summary(
        _records_for_group(windows, suite, task),
        _records_for_group(frame_views, suite, task),
        _records_for_group(box_pairs, suite, task),
        _records_for_group(metadata_without_mask, suite, task),
        _records_for_group(segmentation_orphans, suite, task),
        _records_for_group(canvas_invalid, suite, task),
    )


def audit_evaluation_data(
    index_path: str | pathlib.Path,
    manifest_path: str | pathlib.Path,
    *,
    expected_windows: int = EXPECTED_WINDOWS,
    expected_identity: dict[str, str] | None = None,
    worktree_provenance: tuple[list[str], dict[str, str]] | None = None,
) -> dict[str, Any]:
    index_path = pathlib.Path(index_path).expanduser().resolve()
    manifest_path = pathlib.Path(manifest_path).expanduser().resolve()
    index_sha256 = file_sha256(index_path)
    manifest_sha256 = file_sha256(manifest_path)
    index = LiberoPlusIndex.load(index_path)
    manifest = LiberoPlusSplitManifest.load(manifest_path)
    observed_identity = {
        "index_sha256": index_sha256,
        "index_source_fingerprint": index.source_fingerprint,
        "manifest_sha256": manifest_sha256,
        "manifest_fingerprint": manifest.manifest_fingerprint,
        "evaluation_fingerprint": manifest.evaluation_fingerprint,
    }
    if expected_identity is not None:
        _require_expected_identity(observed_identity, expected_identity)

    if manifest.index_sha256 != index_sha256:
        raise ValueError(f"Manifest index SHA256 mismatch: {manifest.index_sha256} != {index_sha256}")
    if manifest.index_source_fingerprint != index.source_fingerprint:
        raise ValueError("Manifest and index source fingerprints differ")
    index_contract = (index.action_horizon, index.history_frames, index.max_objects, index.stride)
    manifest_contract = (
        manifest.action_horizon,
        manifest.history_frames,
        manifest.max_objects,
        manifest.stride,
    )
    if index_contract != manifest_contract:
        raise ValueError(f"Manifest and index contracts differ: {manifest_contract} != {index_contract}")
    if index.history_frames != HISTORY_FRAMES:
        raise ValueError(f"Audit requires history_frames={HISTORY_FRAMES}, got {index.history_frames}")

    sample_ids = tuple(manifest.evaluation_sample_ids)
    if len(sample_ids) != expected_windows or manifest.evaluation_window_count != expected_windows:
        raise ValueError(
            f"Audit requires exactly {expected_windows} evaluation windows, got "
            f"{len(sample_ids)} IDs and manifest count {manifest.evaluation_window_count}"
        )
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("Evaluation sample IDs must be unique")
    sample_id_digest = ordered_sample_id_sha256(sample_ids)
    if sample_id_digest != manifest.evaluation_fingerprint:
        raise ValueError("Ordered evaluation sample-ID digest does not match the manifest")

    entries_by_id: dict[str, LiberoPlusIndexEntry] = {}
    for entry in index.entries:
        entry_id = _sample_id(entry)
        if entry_id in entries_by_id:
            raise ValueError(f"Index contains duplicate sample ID {entry_id!r}")
        entries_by_id[entry_id] = entry
    missing_ids = [sample_id for sample_id in sample_ids if sample_id not in entries_by_id]
    if missing_ids:
        raise ValueError(f"Evaluation sample IDs are absent from the index: {missing_ids[:3]}")

    windows: list[dict[str, Any]] = []
    frame_views: list[dict[str, Any]] = []
    box_pairs: list[dict[str, Any]] = []
    metadata_without_mask: list[dict[str, Any]] = []
    segmentation_orphans: list[dict[str, Any]] = []
    canvas_invalid: list[dict[str, Any]] = []
    hdf5_handles: dict[str, h5py.File] = {}
    metainfo_cache: dict[str, dict[str, Any]] = {}
    try:
        for ordinal, sample_id in enumerate(sample_ids):
            entry = entries_by_id[sample_id]
            if entry.hdf5_path not in hdf5_handles:
                hdf5_handles[entry.hdf5_path] = h5py.File(entry.hdf5_path, "r")
            if entry.metainfo_path not in metainfo_cache:
                metainfo_cache[entry.metainfo_path] = json.loads(
                    pathlib.Path(entry.metainfo_path).read_text(encoding="utf-8")
                )
            shard = hdf5_handles[entry.hdf5_path]
            metainfo = metainfo_cache[entry.metainfo_path]
            demo = shard[f"data/{entry.demo}"]
            task_info = metainfo[entry.task][entry.demo]
            task_nouns_value = task_info.get("task_nouns", [])
            if not isinstance(task_nouns_value, list) or not all(isinstance(noun, str) for noun in task_nouns_value):
                raise ValueError(f"{sample_id} task_nouns must be a list of strings")
            task_nouns = tuple(sorted(set(task_nouns_value)))
            task_noun_set = set(task_nouns)
            history_indices = np.clip(
                np.arange(entry.frame - HISTORY_FRAMES + 1, entry.frame + 1),
                0,
                entry.num_frames - 1,
            ).astype(np.int64)
            raw_union: dict[int, str] = {}
            name_to_id: dict[str, int] = {}
            joined_mask_union: set[int] = set()
            raw_task_relevant_union: set[int] = set()
            joined_task_relevant_union: set[int] = set()

            for history_offset, source_frame_value in enumerate(history_indices):
                source_frame = int(source_frame_value)
                for view_name, metadata_view, segmentation_key, annotation_key in VIEWS:
                    field = f"{sample_id}.history[{history_offset}].{metadata_view}"
                    annotation_frames = task_info[annotation_key]
                    if len(annotation_frames) < entry.num_frames:
                        raise ValueError(f"{field} annotation sequence is shorter than num_frames")
                    annotation = _parse_annotation(annotation_frames[source_frame], field)
                    for object_id, metadata_object in annotation.items():
                        name = metadata_object["name"]
                        if object_id in raw_union and raw_union[object_id] != name:
                            raise ValueError(
                                f"Object ID {object_id} changes name within {sample_id}: "
                                f"{raw_union[object_id]!r} != {name!r}"
                            )
                        if name in name_to_id and name_to_id[name] != object_id:
                            raise ValueError(
                                f"Object name {name!r} changes ID within {sample_id}: {name_to_id[name]} != {object_id}"
                            )
                        raw_union[object_id] = name
                        name_to_id[name] = object_id
                        if name in task_noun_set:
                            raw_task_relevant_union.add(object_id)

                    segmentation_dataset = demo[f"obs/{segmentation_key}"]
                    if segmentation_dataset.shape[0] < entry.num_frames:
                        raise ValueError(f"{field} segmentation sequence is shorter than num_frames")
                    segmentation = _segmentation_array(segmentation_dataset[source_frame], f"{field}.segmentation")
                    annotated_ids = tuple(sorted(annotation))
                    raw_task_relevant_ids = tuple(
                        object_id for object_id in annotated_ids if annotation[object_id]["name"] in task_noun_set
                    )
                    positive_segmentation_ids = tuple(int(value) for value in np.unique(segmentation) if int(value) > 0)
                    joined_ids = tuple(sorted(set(annotated_ids) & set(positive_segmentation_ids)))
                    missing_metadata_ids = tuple(sorted(set(annotated_ids) - set(positive_segmentation_ids)))
                    orphan_ids = tuple(sorted(set(positive_segmentation_ids) - set(annotated_ids)))
                    joined_mask_union.update(joined_ids)
                    joined_task_relevant_ids = tuple(
                        object_id for object_id in joined_ids if annotation[object_id]["name"] in task_noun_set
                    )
                    joined_task_relevant_union.update(joined_task_relevant_ids)

                    partition, partition_ids = resize_instance_partition(segmentation, annotated_ids)
                    field_statistics = _field_statistics(partition)
                    channel_by_id = {object_id: channel + 1 for channel, object_id in enumerate(partition_ids)}
                    for object_id in missing_metadata_ids:
                        metadata_object = annotation[object_id]
                        metadata_without_mask.append(
                            {
                                "sample_id": sample_id,
                                "ordinal": ordinal,
                                "suite": entry.suite,
                                "task": entry.task,
                                "demo": entry.demo,
                                "history_offset": history_offset,
                                "source_frame": source_frame,
                                "view": metadata_view,
                                **metadata_object,
                            }
                        )
                    segmentation_orphans.extend(
                        [
                            {
                                "sample_id": sample_id,
                                "ordinal": ordinal,
                                "suite": entry.suite,
                                "task": entry.task,
                                "demo": entry.demo,
                                "history_offset": history_offset,
                                "source_frame": source_frame,
                                "view": metadata_view,
                                "object_id": object_id,
                                "pixel_count": int(np.sum(segmentation == object_id)),
                            }
                            for object_id in orphan_ids
                        ]
                    )

                    for metadata_object in annotation.values():
                        reasons = _canvas_invalid_reasons(metadata_object["metadata_raw"])
                        if reasons:
                            canvas_invalid.append(
                                {
                                    "sample_id": sample_id,
                                    "ordinal": ordinal,
                                    "suite": entry.suite,
                                    "task": entry.task,
                                    "demo": entry.demo,
                                    "history_offset": history_offset,
                                    "source_frame": source_frame,
                                    "view": metadata_view,
                                    **metadata_object,
                                    "reasons": reasons,
                                }
                            )

                    with torch.no_grad():
                        for object_id in joined_ids:
                            metadata_object = annotation[object_id]
                            tight_box = tight_xywh(segmentation, object_id)
                            candidates = _metadata_candidates(metadata_object["metadata_raw"])
                            soft_box = soft_boundary_box(partition[channel_by_id[object_id]]).cpu().numpy().tolist()
                            soft_to_metadata_giou = _aligned_giou(soft_box, candidates["xywh"])
                            box_pairs.append(
                                {
                                    "sample_id": sample_id,
                                    "ordinal": ordinal,
                                    "suite": entry.suite,
                                    "task": entry.task,
                                    "demo": entry.demo,
                                    "history_offset": history_offset,
                                    "source_frame": source_frame,
                                    "view_name": view_name,
                                    "view": metadata_view,
                                    "canvas_height": int(segmentation.shape[0]),
                                    "canvas_width": int(segmentation.shape[1]),
                                    **metadata_object,
                                    "metadata_candidates": candidates,
                                    "tight_xywh": tight_box,
                                    "soft_boundary_xywh": soft_box,
                                    "coco_256_area_bucket": _coco_size_bucket(candidates["xywh"]),
                                    "aligned_giou": {
                                        "soft_boundary_to_metadata_xywh": soft_to_metadata_giou,
                                    },
                                    "errors": {
                                        "tight_to_metadata": {
                                            convention: _absolute_error(tight_box, candidates[convention])
                                            for convention in CONVENTIONS
                                        },
                                        "soft_boundary_to_metadata_xywh": _absolute_error(soft_box, candidates["xywh"]),
                                        "soft_boundary_to_tight": _absolute_error(soft_box, tight_box),
                                    },
                                }
                            )

                    frame_views.append(
                        {
                            "sample_id": sample_id,
                            "ordinal": ordinal,
                            "suite": entry.suite,
                            "task": entry.task,
                            "demo": entry.demo,
                            "history_offset": history_offset,
                            "source_frame": source_frame,
                            "view_name": view_name,
                            "view": metadata_view,
                            "canvas_height": int(segmentation.shape[0]),
                            "canvas_width": int(segmentation.shape[1]),
                            "raw_annotation_ids": list(annotated_ids),
                            "raw_annotation_count": len(annotated_ids),
                            "raw_task_relevant_ids": list(raw_task_relevant_ids),
                            "raw_task_relevant_count": len(raw_task_relevant_ids),
                            "joined_mask_ids": list(joined_ids),
                            "joined_mask_count": len(joined_ids),
                            "joined_task_relevant_ids": list(joined_task_relevant_ids),
                            "joined_task_relevant_count": len(joined_task_relevant_ids),
                            "metadata_without_mask_ids": list(missing_metadata_ids),
                            "segmentation_orphan_ids": list(orphan_ids),
                            "field_statistics": field_statistics,
                        }
                    )

            raw_ids = sorted(raw_union)
            mask_ids = sorted(joined_mask_union)
            raw_task_ids = sorted(raw_task_relevant_union)
            joined_task_ids = sorted(joined_task_relevant_union)
            windows.append(
                {
                    "sample_id": sample_id,
                    "ordinal": ordinal,
                    "suite": entry.suite,
                    "task": entry.task,
                    "demo": entry.demo,
                    "frame": entry.frame,
                    "history_indices": [int(value) for value in history_indices],
                    "task_nouns": list(task_nouns),
                    "raw_annotation_union": [
                        {"object_id": object_id, "name": raw_union[object_id]} for object_id in raw_ids
                    ],
                    "raw_annotation_union_count": len(raw_ids),
                    "raw_annotation_candidate_k": _candidate_capacity(len(raw_ids)),
                    "joined_mask_union_ids": mask_ids,
                    "joined_mask_union_count": len(mask_ids),
                    "joined_mask_candidate_k": _candidate_capacity(len(mask_ids)),
                    "raw_task_relevant_union_ids": raw_task_ids,
                    "raw_task_relevant_union_count": len(raw_task_ids),
                    "raw_task_relevant_kact8_overflow": len(raw_task_ids) > ACTION_SLOT_CAPACITY,
                    "joined_task_relevant_union_ids": joined_task_ids,
                    "joined_task_relevant_union_count": len(joined_task_ids),
                    "joined_task_relevant_kact8_overflow": len(joined_task_ids) > ACTION_SLOT_CAPACITY,
                }
            )
    finally:
        for handle in hdf5_handles.values():
            handle.close()

    expected_frame_views = expected_windows * HISTORY_FRAMES * len(VIEWS)
    if len(frame_views) != expected_frame_views:
        raise ValueError(f"Audit requires {expected_frame_views} frame-view records, got {len(frame_views)}")

    suites = sorted({record["suite"] for record in windows})
    tasks = sorted({(record["suite"], record["task"]) for record in windows})
    groups = {
        "global": _group_summary(
            windows,
            frame_views,
            box_pairs,
            metadata_without_mask,
            segmentation_orphans,
            canvas_invalid,
        ),
        "by_suite": {
            suite: _audit_group(
                suite,
                None,
                windows,
                frame_views,
                box_pairs,
                metadata_without_mask,
                segmentation_orphans,
                canvas_invalid,
            )
            for suite in suites
        },
        "by_task": {
            f"{suite}/{task}": _audit_group(
                suite,
                task,
                windows,
                frame_views,
                box_pairs,
                metadata_without_mask,
                segmentation_orphans,
                canvas_invalid,
            )
            for suite, task in tasks
        },
    }
    selected_perception_k = groups["global"]["selected_perception_k"]
    if selected_perception_k is None:
        raise ValueError(
            f"No candidate perception capacity {CANDIDATE_CAPACITIES} covers every raw annotation-union window"
        )
    worktree_identity = None
    if worktree_provenance is not None:
        dirty_files, dirty_file_sha256 = worktree_provenance
        worktree_identity = {
            "dirty_files": dirty_files,
            "dirty_file_sha256": dirty_file_sha256,
        }
    global_field_statistics = groups["global"]["field_statistics"]
    background_mass_positive = global_field_statistics["background_mass_fraction"]["mean"] > 0.0
    foreground_mass_positive = global_field_statistics["foreground_mass_fraction"]["mean"] > 0.0

    result = {
        "schema": AUDIT_SCHEMA,
        "version": AUDIT_VERSION,
        "identity": {
            "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=_REPO_ROOT, text=True).strip(),
            "script_sha256": file_sha256(_SCRIPT_PATH),
            "index_path": str(index_path),
            "index_sha256": index_sha256,
            "index_source_fingerprint": index.source_fingerprint,
            "manifest_path": str(manifest_path),
            "manifest_sha256": manifest_sha256,
            "manifest_fingerprint": manifest.manifest_fingerprint,
            "evaluation_fingerprint": manifest.evaluation_fingerprint,
            "ordered_sample_id_sha256": sample_id_digest,
            "canonical": {
                "expected": expected_identity,
                "observed": observed_identity,
                "verified": expected_identity is not None,
            },
            "worktree_provenance": worktree_identity,
        },
        "contract": {
            "history_frames": HISTORY_FRAMES,
            "views": [view[1] for view in VIEWS],
            "field_size": FIELD_SIZE,
            "candidate_capacities": list(CANDIDATE_CAPACITIES),
            "selected_perception_k": "minimum candidate with zero raw annotation-union overflow windows",
            "action_slot_capacity": ACTION_SLOT_CAPACITY,
            "task_relevance": "exact object-name membership in task_nouns",
            "tight_box_definition": "[xmin/W,ymin/H,(xmax-xmin+1)/W,(ymax-ymin+1)/H]",
            "join_key": "positive integer instance ID only; no name or order fallback",
            "segmentation_orphans": "reported as orphan/background and excluded from joined mask capacity",
            "soft_boundary_operator": {
                "partition": "one-hot [background, ascending annotated instance IDs]",
                "resize": "bilinear 16x16, align_corners=false, antialias=true",
                "axis_presence": "c=1-prod(1-p) over the orthogonal axis",
                "left_mass": "c*exclusive_cumprod_left(1-c)",
                "right_mass": "c*exclusive_cumprod_right(1-c)",
                "coordinates": "conditional expected patch left/right/top/bottom edges, returned as top-left xywh",
                "implementation_scope": "PyTorch mathematical/data audit; production JAX must pass numeric parity tests",
            },
            "aligned_giou": "standard aligned generalized IoU on top-left normalized xywh; undefined for nonpositive extent",
            "coco_256_area_buckets": {
                "reference_canvas": [COCO_REFERENCE_SIZE, COCO_REFERENCE_SIZE],
                "small": "pixel area < 32^2",
                "medium": "32^2 <= pixel area < 96^2",
                "large": "pixel area >= 96^2",
            },
            "field_statistics": {
                "background_mass_fraction": "mean background probability over 16x16 patches",
                "foreground_mass_fraction": "mean summed annotated-object probability over 16x16 patches",
                "partition_max_error": "max absolute channel-sum error over patches",
                "mean_categorical_entropy": "mean -sum(p*ln(p)) over patches with 0*ln(0)=0",
            },
        },
        "hard_gates": {
            "finite": True,
            "unambiguous_instance_id_join": True,
            "unique_evaluation_sample_ids": True,
            "evaluation_window_count": len(windows),
            "frame_view_count": len(frame_views),
            "channel_partition": True,
            "field_statistics_finite": True,
            "field_background_mass_positive": background_mass_positive,
            "field_foreground_mass_positive": foreground_mass_positive,
            "selected_perception_k": selected_perception_k,
            "raw_task_relevant_kact8_overflow_windows": groups["global"]["capacity"][
                "window_raw_task_relevant_union_kact8"
            ]["overflow"],
            **({"canonical_identity_verified": True} if expected_identity is not None else {}),
            **({"worktree_provenance_verified": True} if worktree_provenance is not None else {}),
        },
        "summary": groups,
        "records": {
            "windows": windows,
            "frame_views": frame_views,
            "box_pairs": box_pairs,
            "unmatched": {
                "metadata_without_mask": metadata_without_mask,
                "segmentation_orphans": segmentation_orphans,
            },
            "metadata_canvas_invalid": canvas_invalid,
        },
    }
    json.dumps(result, allow_nan=False, separators=(",", ":"), sort_keys=True)
    return result


def _require_formal_hard_gates(result: dict[str, Any]) -> None:
    hard_gates = result["hard_gates"]
    if hard_gates["raw_task_relevant_kact8_overflow_windows"] != 0:
        raise ValueError(
            "Formal audit requires zero raw task-relevant Kact=8 overflow windows, got "
            f"{hard_gates['raw_task_relevant_kact8_overflow_windows']}"
        )
    for gate in (
        "canonical_identity_verified",
        "worktree_provenance_verified",
        "field_background_mass_positive",
        "field_foreground_mass_positive",
    ):
        if hard_gates.get(gate) is not True:
            raise ValueError(f"Formal audit hard gate failed: {gate}")


def audit_sidecar_path(output: str | pathlib.Path) -> pathlib.Path:
    return pathlib.Path(f"{pathlib.Path(output)}.sha256")


def verify_audit_sidecar(output: str | pathlib.Path) -> dict[str, Any]:
    output = pathlib.Path(output)
    sidecar = audit_sidecar_path(output)
    document = json.loads(sidecar.read_text(encoding="utf-8"))
    expected = {
        "schema": SIDECAR_SCHEMA,
        "version": 1,
        "algorithm": "sha256",
        "output": output.name,
        "output_sha256": file_sha256(output),
    }
    if document != expected:
        raise ValueError(f"Audit SHA256 sidecar mismatch: {document!r} != {expected!r}")
    return document


def write_audit(
    index_path: str | pathlib.Path,
    manifest_path: str | pathlib.Path,
    output: str | pathlib.Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    output = pathlib.Path(output).expanduser().resolve()
    sidecar = audit_sidecar_path(output)
    for path in (output, sidecar):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refusing to replace existing audit artifact {path}")
    provenance = evidence.require_provenance_worktree(_REPO_ROOT)
    result = audit_evaluation_data(
        index_path,
        manifest_path,
        expected_windows=EXPECTED_WINDOWS,
        expected_identity=canonical_identity(),
        worktree_provenance=provenance,
    )
    _require_formal_hard_gates(result)
    serialized = json.dumps(result, allow_nan=False, separators=(",", ":"), sort_keys=True) + "\n"
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(serialized)
    sidecar_document = {
        "schema": SIDECAR_SCHEMA,
        "version": 1,
        "algorithm": "sha256",
        "output": output.name,
        "output_sha256": file_sha256(output),
    }
    with sidecar.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(sidecar_document, allow_nan=False, separators=(",", ":"), sort_keys=True) + "\n")
    verify_audit_sidecar(output)
    return result, sidecar_document


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", default=str(_REPO_ROOT / "assets/libero_plus/index.json"))
    parser.add_argument("--manifest", default=str(_REPO_ROOT / "protocol/manifests/libero_plus_seed42.json"))
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result, sidecar = write_audit(args.index, args.manifest, args.output)
    print(
        json.dumps(
            {
                "schema": result["schema"],
                "windows": result["summary"]["global"]["windows"],
                "frame_views": result["summary"]["global"]["frame_views"],
                "valid_same_id_box_mask_pairs": result["summary"]["global"]["valid_same_id_box_mask_pairs"],
                "output": str(pathlib.Path(args.output).expanduser().resolve()),
                "output_sha256": sidecar["output_sha256"],
            },
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
