"""Pure operations for fixed projection and causal proposal tracking."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

SOURCE_DIM = 2048
TRACKING_DIM = 64
MAX_TRACKS = 16
PROJECTION_SEED = 20260721


def projection_parameters():
    rng = np.random.default_rng(PROJECTION_SEED)
    permutation = rng.permutation(SOURCE_DIM)
    signs = rng.choice(np.asarray([-1.0, 1.0], dtype=np.float32), size=SOURCE_DIM)
    return permutation, signs


def project_features(features, mask):
    features = np.asarray(features, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    if features.shape[-1] != SOURCE_DIM or features.shape[:-1] != mask.shape:
        raise ValueError(f"Feature/mask shape mismatch: {features.shape}, {mask.shape}")
    permutation, signs = projection_parameters()
    selected = features[..., permutation] * signs[permutation]
    projected = selected.reshape(*features.shape[:-1], TRACKING_DIM, SOURCE_DIM // TRACKING_DIM).sum(-1)
    projected /= np.sqrt(SOURCE_DIM // TRACKING_DIM)
    norms = np.linalg.norm(projected, axis=-1, keepdims=True)
    projected = np.divide(projected, norms, out=np.zeros_like(projected), where=norms > 1e-8)
    projected[~mask] = 0.0
    return projected


def box_iou(left, right):
    left = np.asarray(left, dtype=np.float32)
    right = np.asarray(right, dtype=np.float32)
    if not len(left) or not len(right):
        return np.zeros((len(left), len(right)), dtype=np.float32)
    top_left = np.maximum(left[:, None, :2], right[None, :, :2])
    bottom_right = np.minimum(left[:, None, 2:], right[None, :, 2:])
    size = np.maximum(bottom_right - top_left, 0.0)
    intersection = size[..., 0] * size[..., 1]
    left_area = (left[:, 2] - left[:, 0]) * (left[:, 3] - left[:, 1])
    right_area = (right[:, 2] - right[:, 0]) * (right[:, 3] - right[:, 1])
    return intersection / np.maximum(left_area[:, None] + right_area[None, :] - intersection, 1e-8)


def geometry_to_xyxy(geometry):
    geometry = np.asarray(geometry, dtype=np.float32)
    half = geometry[..., 2:4] / 2.0
    return np.concatenate((geometry[..., :2] - half, geometry[..., :2] + half), axis=-1)


@dataclass
class Track:
    track_id: int
    box: np.ndarray
    appearance: np.ndarray
    velocity: np.ndarray
    age: int
    last_frame: int


class CausalTracker:
    def __init__(self, *, appearance_weight, iou_gate, max_age, cosine_gate=0.75, ema=0.9):
        self.appearance_weight = float(appearance_weight)
        self.iou_gate = float(iou_gate)
        self.max_age = int(max_age)
        self.cosine_gate = float(cosine_gate)
        self.ema = float(ema)
        self.tracks: list[Track] = []
        self.next_track_id = 0
        self.max_active_tracks = 0

    def _predicted_boxes(self):
        boxes = []
        for track in self.tracks:
            predicted = track.box.copy()
            shift = track.velocity * max(track.age, 1)
            predicted[[0, 2]] += shift[0]
            predicted[[1, 3]] += shift[1]
            boxes.append(np.clip(predicted, 0.0, 1.0))
        return np.asarray(boxes, dtype=np.float32)

    def _new_track(self, box, appearance, frame):
        track = Track(
            track_id=self.next_track_id,
            box=box.copy(),
            appearance=appearance.copy(),
            velocity=np.zeros(2, dtype=np.float32),
            age=0,
            last_frame=frame,
        )
        self.next_track_id += 1
        self.tracks.append(track)
        return track.track_id

    def update(self, boxes, appearances, frame):
        boxes = np.asarray(boxes, dtype=np.float32)
        appearances = np.asarray(appearances, dtype=np.float32)
        for track in self.tracks:
            track.age += 1
        output = np.full(len(boxes), -1, dtype=np.int32)
        matched_tracks = set()
        matched_detections = set()
        if self.tracks and len(boxes):
            overlaps = box_iou(self._predicted_boxes(), boxes)
            track_features = np.stack([track.appearance for track in self.tracks])
            cosine = np.clip(track_features @ appearances.T, -1.0, 1.0)
            affinity = (1.0 - self.appearance_weight) * overlaps + self.appearance_weight * ((cosine + 1.0) / 2.0)
            allowed = overlaps >= self.iou_gate
            if self.appearance_weight > 0:
                allowed |= cosine >= self.cosine_gate
            cost = np.where(allowed, 1.0 - affinity, 1e6)
            track_indices, detection_indices = linear_sum_assignment(cost)
            for track_index, detection_index in zip(track_indices, detection_indices, strict=True):
                if not allowed[track_index, detection_index]:
                    continue
                track = self.tracks[int(track_index)]
                previous_center = np.asarray(
                    [(track.box[0] + track.box[2]) / 2.0, (track.box[1] + track.box[3]) / 2.0]
                )
                new_center = np.asarray(
                    [(boxes[detection_index, 0] + boxes[detection_index, 2]) / 2.0,
                     (boxes[detection_index, 1] + boxes[detection_index, 3]) / 2.0]
                )
                track.velocity = (new_center - previous_center).astype(np.float32)
                track.box = boxes[detection_index].copy()
                appearance = self.ema * track.appearance + (1.0 - self.ema) * appearances[detection_index]
                norm = np.linalg.norm(appearance)
                track.appearance = appearance / norm if norm > 1e-8 else appearance
                track.age = 0
                track.last_frame = frame
                output[detection_index] = track.track_id
                matched_tracks.add(int(track_index))
                matched_detections.add(int(detection_index))

        self.tracks = [track for track in self.tracks if track.age <= self.max_age]
        for detection_index in range(len(boxes)):
            if detection_index in matched_detections:
                continue
            while len(self.tracks) >= MAX_TRACKS:
                victim = max(self.tracks, key=lambda track: (track.age, -track.last_frame, -track.track_id))
                self.tracks.remove(victim)
            output[detection_index] = self._new_track(boxes[detection_index], appearances[detection_index], frame)
        self.max_active_tracks = max(self.max_active_tracks, len(self.tracks))
        if np.any(output < 0) or len(self.tracks) > MAX_TRACKS:
            raise RuntimeError("Tracker assignment invariant failed")
        return output
