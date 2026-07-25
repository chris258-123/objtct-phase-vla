"""Episode-sequential inputs for object-addressed progress training."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from openpi.training.progress_query import HISTORY
from openpi.training.progress_query import MAX_SLOTS
from openpi.training.progress_query import NULL_SLOT
from openpi.training.progress_query_index import ProgressQueryIndex
from openpi.training.progress_sidecar import ProgressSidecar
from openpi.training.progress_sidecar import file_sha256


@dataclass(frozen=True)
class ProgressNormalization:
    proprio_mean: np.ndarray
    proprio_std: np.ndarray
    action_mean: np.ndarray
    action_std: np.ndarray
    geometry_mean: np.ndarray
    geometry_std: np.ndarray

    def as_dict(self) -> dict[str, list[float]]:
        return {
            name: getattr(self, name).astype(np.float32).tolist()
            for name in (
                "proprio_mean",
                "proprio_std",
                "action_mean",
                "action_std",
                "geometry_mean",
                "geometry_std",
            )
        }


@dataclass(frozen=True)
class ProgressEpisodeBatch:
    episode_index: int
    episode_key: str
    split_id: int
    visual_history: np.ndarray
    history_valid: np.ndarray
    tracked_slots: np.ndarray
    geometry: np.ndarray
    slot_mask: np.ndarray
    proprio_history: np.ndarray
    previous_action: np.ndarray
    previous_action_valid: np.ndarray
    language: np.ndarray
    phase: np.ndarray
    primitive: np.ndarray
    skill: np.ndarray
    transition: np.ndarray
    completion: np.ndarray
    role_address: np.ndarray
    role_valid: np.ndarray
    uncertainty: np.ndarray


def fixed_query_positions(frame_indices: np.ndarray, stride: int) -> np.ndarray:
    if stride <= 0 or not np.array_equal(frame_indices, np.arange(len(frame_indices), dtype=frame_indices.dtype)):
        raise ValueError("Progress query frames must be contiguous and stride must be positive")
    return np.arange(0, len(frame_indices), stride, dtype=np.int64)


def causal_history_rows(
    source_rows: np.ndarray, query_positions: np.ndarray, history: int = HISTORY
) -> tuple[np.ndarray, np.ndarray]:
    if not np.array_equal(np.diff(source_rows), np.ones(max(len(source_rows) - 1, 0), dtype=source_rows.dtype)):
        raise ValueError("Progress-query source rows must be contiguous within an episode")
    rows = np.full((len(query_positions), history), -1, dtype=np.int64)
    valid = np.zeros((len(query_positions), history), dtype=np.bool_)
    for query_index, position in enumerate(query_positions):
        start = max(0, int(position) - history + 1)
        selected = source_rows[start : int(position) + 1]
        rows[query_index, -len(selected) :] = selected
        valid[query_index, -len(selected) :] = True
    return rows, valid


def aggregate_query_transitions(transition: np.ndarray, query_positions: np.ndarray) -> np.ndarray:
    aggregated = np.zeros(len(query_positions), dtype=np.bool_)
    previous = -1
    for query_index, position in enumerate(query_positions):
        aggregated[query_index] = bool(np.any(transition[previous + 1 : int(position) + 1]))
        previous = int(position)
    return aggregated


def gather_tracked_slot_features(
    learned_slots: np.ndarray,
    source_indices: np.ndarray,
    slot_mask: np.ndarray,
    current_source_rows: np.ndarray,
) -> np.ndarray:
    if source_indices.shape != slot_mask.shape or source_indices.shape != (len(current_source_rows), MAX_SLOTS):
        raise ValueError("Tracked-slot source indices violate the 16-slot contract")
    if not np.array_equal(source_indices >= 0, slot_mask):
        raise ValueError("Tracked-slot source validity differs from slot mask")
    valid_sources = source_indices[slot_mask]
    current_rows = np.repeat(current_source_rows, MAX_SLOTS)[slot_mask.reshape(-1)]
    if np.any(valid_sources // MAX_SLOTS > current_rows):
        raise ValueError("Tracked-slot memory contains a future-frame source")
    features = np.zeros((*source_indices.shape, learned_slots.shape[-1]), dtype=np.float32)
    features[slot_mask] = np.asarray(
        learned_slots.reshape(-1, learned_slots.shape[-1])[valid_sources], dtype=np.float32
    )
    return features


def authenticate_frozen_feature_files(
    report: dict,
    visual_features_path: Path,
    language_features_path: Path,
) -> dict[str, str]:
    if report.get("status") != "PASS":
        raise ValueError("Frozen feature summary is not a released PASS artifact")
    authenticated = {
        "visual_features": file_sha256(visual_features_path),
        "language_features": file_sha256(language_features_path),
    }
    for name, sha256 in authenticated.items():
        if report.get(f"{name}_sha256") != sha256:
            raise ValueError(f"Frozen feature summary {name} hash does not match its feature file")
    return authenticated


class ProgressQuerySources:
    """Mmap-backed frozen perception sources joined through the audited query index."""

    def __init__(
        self,
        *,
        sidecar_dir: str | Path,
        index_dir: str | Path,
        proprio_path: str | Path,
        visual_features_path: str | Path,
        visual_features_summary_path: str | Path,
        language_features_path: str | Path,
        learned_slots_path: str | Path,
        learned_slots_report_path: str | Path,
        tracked_slots_path: str | Path,
    ) -> None:
        self.sidecar = ProgressSidecar(sidecar_dir)
        self.index = ProgressQueryIndex(index_dir, sidecar=self.sidecar)
        self.paths = {
            "sidecar_report": self.sidecar.directory / "report.json",
            "index_report": self.index.directory / "report.json",
            "proprio": Path(proprio_path).expanduser().resolve(),
            "visual_features": Path(visual_features_path).expanduser().resolve(),
            "visual_features_summary": Path(visual_features_summary_path).expanduser().resolve(),
            "language_features": Path(language_features_path).expanduser().resolve(),
            "learned_slots": Path(learned_slots_path).expanduser().resolve(),
            "learned_slots_report": Path(learned_slots_report_path).expanduser().resolve(),
            "tracked_slots": Path(tracked_slots_path).expanduser().resolve(),
        }
        with np.load(self.paths["proprio"], allow_pickle=False) as archive:
            manifest = str(archive["manifest_sha256"])
            self.full_proprio = np.asarray(archive["full_proprio"], dtype=np.float32)
            self.legacy_episode_indices = np.asarray(archive["episode_indices"])
            self.episode_names = np.asarray(archive["episode_names"]).astype(str)
        if self.full_proprio.ndim != 2 or self.legacy_episode_indices.shape != (len(self.full_proprio),):
            raise ValueError("Progress-query proprio episode indices are not row-aligned")
        if self.episode_names.ndim != 1 or len(set(self.episode_names.tolist())) != len(self.episode_names):
            raise ValueError("Progress-query proprio episode names must be unique")
        if np.any(self.legacy_episode_indices < 0) or np.any(self.legacy_episode_indices >= len(self.episode_names)):
            raise ValueError("Progress-query proprio episode indices point outside episode names")
        if manifest != self.index.report["training_manifest_fingerprint"]:
            raise ValueError("Progress-query proprio source has a different approved manifest")
        if file_sha256(self.paths["proprio"]) != self.index.report["proprio_sha256"]:
            raise ValueError("Progress-query proprio source hash differs from its index")
        with np.load(self.paths["tracked_slots"], allow_pickle=False) as archive:
            if str(archive["manifest_sha256"]) != manifest:
                raise ValueError("Progress-query tracked slots have a different approved manifest")
            self.tracked_source_indices = np.asarray(archive["source_indices"])
            self.tracked_geometry = np.asarray(archive["geometry"], dtype=np.float32)
            self.tracked_slot_mask = np.asarray(archive["slot_mask"])
        if file_sha256(self.paths["tracked_slots"]) != self.index.report["tracked_slots_sha256"]:
            raise ValueError("Progress-query tracked-slot source hash differs from its index")

        visual_report = json.loads(self.paths["visual_features_summary"].read_text(encoding="utf-8"))
        feature_hashes = authenticate_frozen_feature_files(
            visual_report,
            self.paths["visual_features"],
            self.paths["language_features"],
        )
        self.visual_features = np.load(self.paths["visual_features"], mmap_mode="r")
        self.language_features = np.load(self.paths["language_features"], mmap_mode="r")
        self.learned_slots = np.load(self.paths["learned_slots"], mmap_mode="r")
        learned_report = json.loads(self.paths["learned_slots_report"].read_text(encoding="utf-8"))
        legacy_rows = len(self.full_proprio)
        if (
            self.visual_features.shape != (legacy_rows, 2, 2048)
            or self.visual_features.dtype != np.float16
            or self.learned_slots.shape != (legacy_rows, MAX_SLOTS, 2048)
            or self.learned_slots.dtype != np.float16
            or self.language_features.shape != (40, 2048)
            or self.language_features.dtype != np.float16
        ):
            raise ValueError("Frozen progress-query feature sources violate their released shape contract")
        if (
            visual_report.get("manifest_sha256") != manifest
            or visual_report.get("rows") != legacy_rows
            or visual_report.get("visual_shape") != [legacy_rows, 2, 2048]
            or visual_report.get("visual_dtype") != "float16"
            or visual_report.get("visual_finite") is not True
            or visual_report.get("language_shape") != [40, 2048]
            or visual_report.get("language_finite") is not True
        ):
            raise ValueError("Frozen visual feature summary does not authenticate its feature file")
        learned_slots_sha256 = file_sha256(self.paths["learned_slots"])
        if (
            learned_report.get("status") != "PASS"
            or learned_report.get("manifest_sha256") != manifest
            or learned_report.get("visual_slots_sha256") != learned_slots_sha256
        ):
            raise ValueError("Frozen learned-slot report does not authenticate its feature file")
        expected_tracked_shape = (legacy_rows, MAX_SLOTS)
        if (
            self.tracked_source_indices.shape != expected_tracked_shape
            or self.tracked_geometry.shape != (*expected_tracked_shape, 8)
            or self.tracked_slot_mask.shape != expected_tracked_shape
        ):
            raise ValueError("Frozen tracked-slot arrays violate their released shape contract")

        self.sidecar_rows = self.index.arrays["sidecar_rows"]
        self.source_rows = self.index.arrays["source_rows"]
        self.split_ids = self.index.arrays["split_ids"]
        self.task_indices = self.index.arrays["task_indices"]
        self.episode_indices = self.sidecar.array("episode_indices")[self.sidecar_rows]
        self.frame_indices = self.sidecar.array("frame_indices")[self.sidecar_rows]
        unique_episodes, first_rows, counts = np.unique(self.episode_indices, return_index=True, return_counts=True)
        self.episode_ranges = {
            int(episode): np.arange(start, start + count, dtype=np.int64)
            for episode, start, count in zip(unique_episodes, first_rows, counts, strict=True)
        }
        for rows in self.episode_ranges.values():
            if len(np.unique(self.split_ids[rows])) != 1 or len(np.unique(self.task_indices[rows])) != 1:
                raise ValueError("Progress-query split and task identity must be constant within an episode")
        role_targets = self.index.arrays["role_slot_targets"]
        active_targets = role_targets < NULL_SLOT
        target_rows, target_roles = np.nonzero(active_targets)
        target_slots = role_targets[target_rows, target_roles]
        if np.any(~self.tracked_slot_mask[self.source_rows[target_rows], target_slots]):
            raise ValueError("Progress-query role address points to an inactive tracked slot")
        self._authenticated_hashes = {
            "proprio": self.index.report["proprio_sha256"],
            "tracked_slots": self.index.report["tracked_slots_sha256"],
            "learned_slots": learned_slots_sha256,
            **feature_hashes,
        }

    def episode_ids(self, split_id: int) -> list[int]:
        return [episode for episode, rows in self.episode_ranges.items() if int(self.split_ids[rows[0]]) == split_id]

    def normalization(self) -> ProgressNormalization:
        train_rows = np.flatnonzero(self.split_ids == 0)
        source_rows = np.asarray(self.source_rows[train_rows])
        proprio = self.full_proprio[source_rows]
        valid_action = np.asarray(self.index.arrays["previous_action_valid"][train_rows])
        actions = np.asarray(self.index.arrays["previous_actions"][train_rows][valid_action], dtype=np.float32)
        geometry = self.tracked_geometry[source_rows]
        slot_mask = self.tracked_slot_mask[source_rows]
        visible_geometry = geometry[slot_mask]
        return ProgressNormalization(
            proprio_mean=proprio.mean(axis=0),
            proprio_std=np.maximum(proprio.std(axis=0), 1e-6),
            action_mean=actions.mean(axis=0),
            action_std=np.maximum(actions.std(axis=0), 1e-6),
            geometry_mean=visible_geometry.mean(axis=0),
            geometry_std=np.maximum(visible_geometry.std(axis=0), 1e-6),
        )

    def source_fingerprints(self) -> dict[str, str]:
        fingerprints = dict(self._authenticated_hashes)
        for name, path in self.paths.items():
            if name not in fingerprints:
                fingerprints[name] = file_sha256(path)
        return fingerprints

    def load_episode(
        self, episode_index: int, *, stride: int, normalization: ProgressNormalization
    ) -> ProgressEpisodeBatch:
        rows = self.episode_ranges[episode_index]
        sidecar_rows = np.asarray(self.sidecar_rows[rows])
        source_rows = np.asarray(self.source_rows[rows])
        positions = fixed_query_positions(np.asarray(self.frame_indices[rows]), stride)
        query_rows = rows[positions]
        query_sidecar_rows = sidecar_rows[positions]
        query_source_rows = source_rows[positions]
        history_rows, history_valid = causal_history_rows(source_rows, positions)

        visual_history = np.zeros((len(positions), HISTORY, 2, 2048), dtype=np.float32)
        proprio_history = np.zeros((len(positions), HISTORY, 8), dtype=np.float32)
        visual_history[history_valid] = np.asarray(self.visual_features[history_rows[history_valid]], dtype=np.float32)
        proprio_history[history_valid] = (
            self.full_proprio[history_rows[history_valid]] - normalization.proprio_mean
        ) / normalization.proprio_std

        slot_mask = self.tracked_slot_mask[query_source_rows]
        tracked_slots = gather_tracked_slot_features(
            self.learned_slots,
            self.tracked_source_indices[query_source_rows],
            slot_mask,
            query_source_rows,
        )
        geometry = (self.tracked_geometry[query_source_rows] - normalization.geometry_mean) / normalization.geometry_std
        geometry[~slot_mask] = 0
        previous_action_valid = np.asarray(self.index.arrays["previous_action_valid"][query_rows])
        previous_action = (
            np.asarray(self.index.arrays["previous_actions"][query_rows], dtype=np.float32) - normalization.action_mean
        ) / normalization.action_std
        previous_action[~previous_action_valid] = 0
        task_index = int(self.task_indices[query_rows[0]])
        language = np.repeat(
            np.asarray(self.language_features[task_index], dtype=np.float32)[None], len(positions), axis=0
        )
        transition = aggregate_query_transitions(np.asarray(self.sidecar.array("transition")[sidecar_rows]), positions)
        episode_key = self.sidecar.sample_ids[int(query_sidecar_rows[0])].rsplit("/", 1)[0]
        return ProgressEpisodeBatch(
            episode_index=episode_index,
            episode_key=episode_key,
            split_id=int(self.split_ids[query_rows[0]]),
            visual_history=visual_history,
            history_valid=history_valid,
            tracked_slots=tracked_slots,
            geometry=geometry.astype(np.float32),
            slot_mask=slot_mask,
            proprio_history=proprio_history,
            previous_action=previous_action,
            previous_action_valid=previous_action_valid,
            language=language,
            phase=np.asarray(self.sidecar.array("phase_ids")[query_sidecar_rows]),
            primitive=np.asarray(self.sidecar.array("primitive_ids")[query_sidecar_rows]),
            skill=np.asarray(self.sidecar.array("skill_ids")[query_sidecar_rows]),
            transition=transition,
            completion=np.asarray(self.sidecar.array("completion")[query_sidecar_rows]),
            role_address=np.asarray(self.index.arrays["role_slot_targets"][query_rows]),
            role_valid=np.asarray(self.sidecar.array("role_valid")[query_sidecar_rows]),
            uncertainty=np.asarray(self.sidecar.array("uncertainty")[query_sidecar_rows]),
        )
