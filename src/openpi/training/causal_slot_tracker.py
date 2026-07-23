"""Online causal data association for fixed-cardinality proposal slots."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class TrackedSlots:
    features: np.ndarray
    geometry: np.ndarray
    mask: np.ndarray
    source_age: np.ndarray


def _geometry_to_xyxy(geometry: np.ndarray) -> np.ndarray:
    center = geometry[:, :2]
    half_size = np.maximum(geometry[:, 2:4], 0.0) / 2.0
    return np.concatenate((center - half_size, center + half_size), axis=-1)


def _box_iou(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left_boxes = _geometry_to_xyxy(left)
    right_boxes = _geometry_to_xyxy(right)
    top_left = np.maximum(left_boxes[:, None, :2], right_boxes[None, :, :2])
    bottom_right = np.minimum(left_boxes[:, None, 2:], right_boxes[None, :, 2:])
    size = np.maximum(bottom_right - top_left, 0.0)
    intersection = size[..., 0] * size[..., 1]
    left_area = np.prod(np.maximum(left_boxes[:, 2:] - left_boxes[:, :2], 0.0), axis=-1)
    right_area = np.prod(np.maximum(right_boxes[:, 2:] - right_boxes[:, :2], 0.0), axis=-1)
    union = left_area[:, None] + right_area[None] - intersection
    return intersection / np.maximum(union, 1e-8)


def _cosine_similarity(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left_norm = left / np.maximum(np.linalg.norm(left, axis=-1, keepdims=True), 1e-8)
    right_norm = right / np.maximum(np.linalg.norm(right, axis=-1, keepdims=True), 1e-8)
    return left_norm @ right_norm.T


class CausalSlotTracker:
    """Tracks current and recently occluded proposals without future observations."""

    def __init__(
        self,
        *,
        max_slots: int = 16,
        max_age: int = 8,
        iou_weight: float = 0.55,
        min_iou: float = 0.05,
        min_cosine: float = 0.70,
    ) -> None:
        if max_slots <= 0 or max_age < 0:
            raise ValueError("max_slots must be positive and max_age must be non-negative")
        if not 0.0 <= iou_weight <= 1.0:
            raise ValueError("iou_weight must be in [0, 1]")
        self.max_slots = max_slots
        self.max_age = max_age
        self.iou_weight = iou_weight
        self.min_iou = min_iou
        self.min_cosine = min_cosine
        self.reset()

    def reset(self) -> None:
        self._features: np.ndarray | None = None
        self._geometry = np.zeros((self.max_slots, 8), dtype=np.float32)
        self._mask = np.zeros(self.max_slots, dtype=np.bool_)
        self._source_age = np.full(self.max_slots, self.max_age + 1, dtype=np.int16)

    def _initialize_features(self, feature_dim: int) -> None:
        if feature_dim <= 0:
            raise ValueError("feature_dim must be positive")
        self._features = np.zeros((self.max_slots, feature_dim), dtype=np.float32)

    def _snapshot(self) -> TrackedSlots:
        if self._features is None:
            raise RuntimeError("Tracker has not received a proposal feature dimension")
        return TrackedSlots(
            features=self._features.copy(),
            geometry=self._geometry.copy(),
            mask=self._mask.copy(),
            source_age=self._source_age.copy(),
        )

    def update(
        self,
        proposal_features: np.ndarray,
        proposal_geometry: np.ndarray,
        proposal_mask: np.ndarray | None = None,
    ) -> TrackedSlots:
        features = np.asarray(proposal_features, dtype=np.float32)
        geometry = np.asarray(proposal_geometry, dtype=np.float32)
        if features.ndim != 2 or geometry.shape != (features.shape[0], 8):
            raise ValueError(f"Proposal shape mismatch: features={features.shape}, geometry={geometry.shape}")
        if features.shape[0] > self.max_slots:
            raise ValueError(f"Received {features.shape[0]} proposals, max_slots={self.max_slots}")
        if proposal_mask is None:
            valid = np.ones(features.shape[0], dtype=np.bool_)
        else:
            valid = np.asarray(proposal_mask, dtype=np.bool_)
            if valid.shape != (features.shape[0],):
                raise ValueError(f"proposal_mask must be {(features.shape[0],)}, got {valid.shape}")
        if not np.isfinite(features[valid]).all() or not np.isfinite(geometry[valid]).all():
            raise ValueError("Valid proposal inputs must be finite")
        if self._features is None:
            self._initialize_features(features.shape[1])
        elif features.shape[1] != self._features.shape[1]:
            raise ValueError(f"Feature dimension changed from {self._features.shape[1]} to {features.shape[1]}")

        self._source_age[self._mask] += 1
        expired = self._mask & (self._source_age > self.max_age)
        self._mask[expired] = False
        self._features[expired] = 0.0
        self._geometry[expired] = 0.0

        detection_indices = np.flatnonzero(valid)
        active_indices = np.flatnonzero(self._mask)
        matched_detections: set[int] = set()
        if len(active_indices) and len(detection_indices):
            active_features = self._features[active_indices]
            detection_features = features[detection_indices]
            iou = _box_iou(self._geometry[active_indices], geometry[detection_indices])
            cosine = _cosine_similarity(active_features, detection_features)
            visual_cost = (1.0 - np.clip(cosine, -1.0, 1.0)) / 2.0
            cost = self.iou_weight * (1.0 - iou) + (1.0 - self.iou_weight) * visual_cost
            tie_break = (
                np.arange(len(active_indices), dtype=np.float32)[:, None] * len(detection_indices)
                + np.arange(len(detection_indices), dtype=np.float32)[None]
            )
            rows, columns = linear_sum_assignment(cost + tie_break * 1e-8)
            for row, column in zip(rows, columns, strict=True):
                if iou[row, column] < self.min_iou and cosine[row, column] < self.min_cosine:
                    continue
                slot = int(active_indices[row])
                detection = int(detection_indices[column])
                self._features[slot] = features[detection]
                self._geometry[slot] = geometry[detection]
                self._source_age[slot] = 0
                matched_detections.add(detection)

        free_slots = iter(np.flatnonzero(~self._mask).tolist())
        for detection_index in detection_indices:
            detection = int(detection_index)
            if detection in matched_detections:
                continue
            try:
                slot = next(free_slots)
            except StopIteration:
                break
            self._features[slot] = features[detection]
            self._geometry[slot] = geometry[detection]
            self._mask[slot] = True
            self._source_age[slot] = 0
        self._source_age[~self._mask] = self.max_age + 1
        return self._snapshot()
