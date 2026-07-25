"""Pure NumPy operations for learned proposal export and supervision matching."""

from __future__ import annotations

import numpy as np

MAX_PROPOSALS = 16
IMAGE_SIZE = 256.0


def box_iou(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left = np.asarray(left, dtype=np.float32)
    right = np.asarray(right, dtype=np.float32)
    if not len(left) or not len(right):
        return np.zeros((len(left), len(right)), dtype=np.float32)
    top_left = np.maximum(left[:, None, :2], right[None, :, :2])
    bottom_right = np.minimum(left[:, None, 2:], right[None, :, 2:])
    sizes = np.maximum(bottom_right - top_left, 0.0)
    intersection = sizes[..., 0] * sizes[..., 1]
    left_area = (left[:, 2] - left[:, 0]) * (left[:, 3] - left[:, 1])
    right_area = (right[:, 2] - right[:, 0]) * (right[:, 3] - right[:, 1])
    union = left_area[:, None] + right_area[None, :] - intersection
    return intersection / np.maximum(union, 1e-8)


def xyxy_to_geometry(boxes: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Convert normalized xyxy proposals to the frozen 8-D proposal geometry."""
    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    if boxes.shape != (len(scores), 4):
        raise ValueError(f"boxes/scores shape mismatch: {boxes.shape}, {scores.shape}")
    widths = np.maximum(boxes[:, 2] - boxes[:, 0], 0.0)
    heights = np.maximum(boxes[:, 3] - boxes[:, 1], 0.0)
    geometry = np.zeros((len(boxes), 8), dtype=np.float32)
    geometry[:, 0] = (boxes[:, 0] + boxes[:, 2]) / 2.0
    geometry[:, 1] = (boxes[:, 1] + boxes[:, 3]) / 2.0
    geometry[:, 2] = widths
    geometry[:, 3] = heights
    geometry[:, 4] = widths * heights
    geometry[:, 5] = scores
    return geometry


def geometry_to_xyxy(geometry: np.ndarray) -> np.ndarray:
    geometry = np.asarray(geometry, dtype=np.float32)
    center = geometry[..., :2]
    half_size = geometry[..., 2:4] / 2.0
    return np.concatenate((center - half_size, center + half_size), axis=-1)


def match_target_proposals(
    proposal_boxes: np.ndarray,
    gt_boxes: np.ndarray,
    target_gt_indices: np.ndarray,
    *,
    threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically match proposals to GT targets one-to-one."""
    target_gt_indices = np.asarray(target_gt_indices, dtype=np.int64)
    proposal_positive = np.zeros(len(proposal_boxes), dtype=bool)
    target_to_proposal = np.full(len(target_gt_indices), -1, dtype=np.int8)
    if not len(proposal_boxes) or not len(target_gt_indices):
        return proposal_positive, target_to_proposal

    overlaps = box_iou(proposal_boxes, gt_boxes[target_gt_indices])
    candidates = []
    for proposal_index, target_index in np.argwhere(overlaps >= threshold):
        candidates.append((-float(overlaps[proposal_index, target_index]), int(proposal_index), int(target_index)))
    used_proposals: set[int] = set()
    used_targets: set[int] = set()
    for _, proposal_index, target_index in sorted(candidates):
        if proposal_index in used_proposals or target_index in used_targets:
            continue
        used_proposals.add(proposal_index)
        used_targets.add(target_index)
        proposal_positive[proposal_index] = True
        target_to_proposal[target_index] = proposal_index
    return proposal_positive, target_to_proposal
