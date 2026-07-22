"""Strict row alignment between progress labels and released causal tracker assets."""

from __future__ import annotations

from contextlib import ExitStack
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from openpi.training.progress_query import MAX_SLOTS
from openpi.training.progress_query import NULL_SLOT
from openpi.training.progress_sidecar import EXPECTED_ELIGIBLE_EPISODES
from openpi.training.progress_sidecar import ROLE_NAMES
from openpi.training.progress_sidecar import ProgressSidecar
from openpi.training.progress_sidecar import file_sha256

FORMAT_VERSION = "progress_query_index_v1"
ARRAY_SPECS = {
    "sidecar_rows": ("sidecar_rows.int64.npy", np.dtype(np.int64), ()),
    "source_rows": ("source_rows.int64.npy", np.dtype(np.int64), ()),
    "split_ids": ("split_ids.uint8.npy", np.dtype(np.uint8), ()),
    "task_indices": ("task_indices.int16.npy", np.dtype(np.int16), ()),
    "previous_actions": ("previous_actions.float32.npy", np.dtype(np.float32), (7,)),
    "previous_action_valid": ("previous_action_valid.bool.npy", np.dtype(np.bool_), ()),
    "role_slot_targets": ("role_slot_targets.uint8.npy", np.dtype(np.uint8), (len(ROLE_NAMES),)),
}


def _eligible_manifest_episodes(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    if (
        manifest.get("total") != 1443
        or manifest.get("training_eligible") != EXPECTED_ELIGIBLE_EPISODES
        or manifest.get("excluded") != 113
        or manifest.get("unresolved_review") != 0
    ):
        raise ValueError("Progress-query index requires the released 1443/1330/113 adjudicated manifest")
    episodes = [item for item in manifest["episodes"] if item.get("training_eligible") is True]
    return sorted(episodes, key=lambda item: (item["suite"], int(item["episode_id"])))


def select_training_cohort(
    episodes: list[dict[str, Any]],
    legacy_episode_names: list[str],
    exclusion_records: list[dict[str, str]],
) -> tuple[list[int], list[str]]:
    latest_names = {f"{item['suite']}/{int(item['episode_id']):04d}" for item in episodes}
    missing = sorted(latest_names - set(legacy_episode_names))
    excluded = [record["episode"] for record in exclusion_records]
    if excluded != sorted(set(excluded)):
        raise ValueError("Progress-query cohort exclusions must be unique and sorted")
    if missing != excluded:
        raise ValueError(f"Released tracker gaps {missing} differ from explicit cohort exclusions {excluded}")
    selected = [
        index
        for index, item in enumerate(episodes)
        if f"{item['suite']}/{int(item['episode_id']):04d}" not in set(excluded)
    ]
    return selected, excluded


def select_role_slot_targets(
    role_object_ids: np.ndarray,
    role_valid: np.ndarray,
    active_object_ids: np.ndarray,
    current_visible: np.ndarray,
    geometry: np.ndarray,
    track_ids: np.ndarray,
) -> np.ndarray:
    targets = np.full(len(ROLE_NAMES), NULL_SLOT, dtype=np.uint8)
    for role_index in np.flatnonzero(role_valid):
        candidates = np.flatnonzero(active_object_ids == role_object_ids[role_index])
        if not len(candidates):
            continue
        selected = min(
            candidates,
            key=lambda slot: (
                not bool(current_visible[slot]),
                float(geometry[slot, 7]),
                int(track_ids[slot]),
                int(slot),
            ),
        )
        targets[role_index] = int(selected)
    return targets


class ProgressQueryIndex:
    def __init__(self, directory: str | Path, *, sidecar: ProgressSidecar):
        self.directory = Path(directory).expanduser().resolve()
        self.report = json.loads((self.directory / "report.json").read_text(encoding="utf-8"))
        if self.report.get("status") != "PASS" or self.report.get("format_version") != FORMAT_VERSION:
            raise ValueError("Progress-query index is not a released v1 artifact")
        if self.report.get("progress_sidecar_report_sha256") != file_sha256(sidecar.directory / "report.json"):
            raise ValueError("Progress-query index is bound to a different progress sidecar")
        rows = int(self.report["rows"])
        self.arrays = {
            name: np.load(self.directory / filename, mmap_mode="r")
            for name, (filename, _, _) in ARRAY_SPECS.items()
        }
        for name, (filename, dtype, tail_shape) in ARRAY_SPECS.items():
            array = self.arrays[name]
            expected = (rows, *tail_shape)
            if array.shape != expected or array.dtype != dtype:
                raise ValueError(f"Progress-query index {name} has {array.shape}/{array.dtype}, expected {expected}/{dtype}")
            record = self.report["files"][filename]
            if record != {
                "dtype": dtype.name,
                "shape": list(expected),
                "sha256": file_sha256(self.directory / filename),
            }:
                raise ValueError(f"Progress-query index file record mismatch for {filename}")
        sidecar_rows = self.arrays["sidecar_rows"]
        if (
            np.any(sidecar_rows < 0)
            or np.any(sidecar_rows >= len(sidecar.sample_ids))
            or not np.all(sidecar_rows[1:] > sidecar_rows[:-1])
        ):
            raise ValueError("Progress-query sidecar rows must be unique, ordered, and in bounds")
        role_valid = sidecar.array("role_valid")[sidecar_rows]
        role_targets = self.arrays["role_slot_targets"]
        if np.any(role_targets >= NULL_SLOT + 1):
            raise ValueError("Progress-query role target is outside 16 slots plus NULL")
        if np.any(role_targets[~role_valid] != NULL_SLOT):
            raise ValueError("Inactive progress roles must target NULL")
        frame = sidecar.array("frame_indices")[sidecar_rows]
        previous_valid = self.arrays["previous_action_valid"]
        if not np.array_equal(previous_valid, frame > 0):
            raise ValueError("Previous-action validity must be exactly frame_index > 0")
        if np.any(self.arrays["previous_actions"][~previous_valid] != 0):
            raise ValueError("Episode-start previous actions must be explicit zeros")


def build_progress_query_index(
    *,
    sidecar_dir: str | Path,
    manifest_path: str | Path,
    libero_root: str | Path,
    proprio_path: str | Path,
    tracked_slots_path: str | Path,
    proposal_track_ids_path: str | Path,
    gt_assignments_path: str | Path,
    cohort_exclusions_path: str | Path,
    output_dir: str | Path,
) -> ProgressQueryIndex:
    sidecar = ProgressSidecar(sidecar_dir)
    manifest_path = Path(manifest_path).expanduser().resolve()
    libero_root = Path(libero_root).expanduser().resolve()
    proprio_path = Path(proprio_path).expanduser().resolve()
    tracked_slots_path = Path(tracked_slots_path).expanduser().resolve()
    proposal_track_ids_path = Path(proposal_track_ids_path).expanduser().resolve()
    gt_assignments_path = Path(gt_assignments_path).expanduser().resolve()
    cohort_exclusions_path = Path(cohort_exclusions_path).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(f"Progress-query index output already exists: {output_dir}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    episodes = _eligible_manifest_episodes(manifest)
    if len(episodes) != EXPECTED_ELIGIBLE_EPISODES:
        raise ValueError("Progress-query index did not find exactly 1330 eligible episodes")
    with np.load(proprio_path, allow_pickle=False) as proprio_archive:
        legacy_manifest = str(proprio_archive["manifest_sha256"])
        legacy_episode_names = [str(name) for name in proprio_archive["episode_names"]]
        legacy_episode_ids = np.asarray(proprio_archive["episode_indices"])
        legacy_frame_indices = np.asarray(proprio_archive["frame_indices"])
        legacy_split_ids = np.asarray(proprio_archive["split_ids"])
        legacy_task_indices = np.asarray(proprio_archive["task_indices"])
    cohort_exclusions = json.loads(cohort_exclusions_path.read_text(encoding="utf-8"))
    if cohort_exclusions.get("format_version") != "progress_query_cohort_exclusions_v1":
        raise ValueError("Progress-query cohort exclusions have an unsupported format")
    exclusion_records = cohort_exclusions.get("episodes")
    if not isinstance(exclusion_records, list) or any(
        set(record) != {"episode", "reason"} or not all(isinstance(value, str) and value for value in record.values())
        for record in exclusion_records
    ):
        raise ValueError("Progress-query cohort exclusions require non-empty episode and reason fields")
    selected_episode_indices, excluded_episode_names = select_training_cohort(
        episodes, legacy_episode_names, exclusion_records
    )
    with np.load(tracked_slots_path, allow_pickle=False) as tracked_archive:
        tracked_manifest = str(tracked_archive["manifest_sha256"])
        tracked_ids = np.asarray(tracked_archive["track_ids"])
        tracked_visible = np.asarray(tracked_archive["current_visible"])
        tracked_geometry = np.asarray(tracked_archive["geometry"])
    proposal_track_ids = np.load(proposal_track_ids_path, mmap_mode="r")
    gt_assignments = np.load(gt_assignments_path, mmap_mode="r")
    if tracked_manifest != legacy_manifest:
        raise ValueError("Released proprio and tracked-slot artifacts have different legacy manifests")
    legacy_rows = len(legacy_frame_indices)
    if proposal_track_ids.shape != (legacy_rows, MAX_SLOTS) or gt_assignments.shape != (legacy_rows, MAX_SLOTS):
        raise ValueError("Released tracker arrays do not match the legacy row contract")
    if (
        tracked_ids.shape != (legacy_rows, MAX_SLOTS)
        or tracked_visible.shape != (legacy_rows, MAX_SLOTS)
        or tracked_geometry.shape != (legacy_rows, MAX_SLOTS, 8)
    ):
        raise ValueError("Released tracked-slot arrays do not match the legacy row contract")
    if legacy_split_ids.shape != (legacy_rows,) or legacy_task_indices.shape != (legacy_rows,):
        raise ValueError("Released proprio labels do not match the legacy row contract")

    legacy_ranges: dict[str, np.ndarray] = {}
    for episode_index, episode_name in enumerate(legacy_episode_names):
        rows = np.flatnonzero(legacy_episode_ids == episode_index)
        if not len(rows) or not np.array_equal(legacy_frame_indices[rows], np.arange(len(rows))):
            raise ValueError(f"Legacy episode rows are not contiguous: {episode_name}")
        legacy_ranges[episode_name] = rows

    episode_indices = sidecar.array("episode_indices")
    selected_sidecar_rows = np.concatenate(
        [np.flatnonzero(episode_indices == episode_index) for episode_index in selected_episode_indices]
    )
    row_count = len(selected_sidecar_rows)
    sidecar_to_output = np.full(len(sidecar.sample_ids), -1, dtype=np.int64)
    sidecar_to_output[selected_sidecar_rows] = np.arange(row_count)
    arrays = {
        "sidecar_rows": selected_sidecar_rows.astype(np.int64),
        "source_rows": np.empty(row_count, dtype=np.int64),
        "split_ids": np.empty(row_count, dtype=np.uint8),
        "task_indices": np.empty(row_count, dtype=np.int16),
        "previous_actions": np.zeros((row_count, 7), dtype=np.float32),
        "previous_action_valid": np.zeros(row_count, dtype=np.bool_),
        "role_slot_targets": np.full((row_count, len(ROLE_NAMES)), NULL_SLOT, dtype=np.uint8),
    }
    frame_indices = sidecar.array("frame_indices")
    role_object_ids = sidecar.array("role_object_ids")
    role_valid = sidecar.array("role_valid")
    metainfo_cache: dict[str, dict[str, Any]] = {}
    required_roles = 0
    observable_roles = 0

    with ExitStack() as stack:
        hdf5_handles: dict[str, h5py.File] = {}
        for episode_index, item in enumerate(episodes):
            episode_name = f"{item['suite']}/{int(item['episode_id']):04d}"
            if episode_name in excluded_episode_names:
                continue
            latest_rows = np.flatnonzero(episode_indices == episode_index)
            annotation = json.loads(Path(item["annotation"]).read_text(encoding="utf-8"))
            task = annotation["task_name"]
            demo_key = annotation["source"]["demo_key"]
            source_rows = legacy_ranges[episode_name]
            eligible_rows = len(source_rows) - 10 + 1
            if len(latest_rows) != eligible_rows or not np.array_equal(frame_indices[latest_rows], np.arange(eligible_rows)):
                raise ValueError(f"Latest and legacy row counts differ for {episode_name}")
            expected_ids = [f"{item['suite']}/{task}/{demo_key}/{frame}" for frame in range(eligible_rows)]
            if list(sidecar.sample_ids[latest_rows[0] : latest_rows[-1] + 1]) != expected_ids:
                raise ValueError(f"Progress sidecar identity differs from manifest for {episode_name}")

            metainfo_path = libero_root / item["suite"] / "metainfo.json"
            metainfo_key = str(metainfo_path)
            if metainfo_key not in metainfo_cache:
                metainfo_cache[metainfo_key] = json.loads(metainfo_path.read_text(encoding="utf-8"))
            demo = metainfo_cache[metainfo_key][task][demo_key]
            frame_boxes = demo["exo_boxes"]
            candidates = sorted({name for boxes in frame_boxes for name in boxes})
            object_id_by_candidate: dict[str, int] = {}
            for candidate in candidates:
                ids = {int(boxes[candidate][0]) for boxes in frame_boxes if candidate in boxes}
                if len(ids) != 1:
                    raise ValueError(f"Object identity changes within {episode_name}/{candidate}: {ids}")
                object_id_by_candidate[candidate] = ids.pop()

            hdf5_path = str(Path(annotation["source"]["hdf5_path"]).expanduser().resolve())
            if hdf5_path not in hdf5_handles:
                hdf5_handles[hdf5_path] = stack.enter_context(h5py.File(hdf5_path, "r"))
            actions = np.asarray(hdf5_handles[hdf5_path][f"data/{demo_key}/actions"], dtype=np.float32)
            if actions.shape != (len(source_rows), 7):
                raise ValueError(f"Action shape differs for {episode_name}: {actions.shape}")

            identity_by_track: dict[int, int] = {}
            for frame in range(eligible_rows):
                source_row = int(source_rows[frame])
                latest_row = int(latest_rows[frame])
                output_row = int(sidecar_to_output[latest_row])
                for proposal_slot in np.flatnonzero(proposal_track_ids[source_row] >= 0):
                    gt_slot = int(gt_assignments[source_row, proposal_slot])
                    if gt_slot >= 0:
                        identity_by_track[int(proposal_track_ids[source_row, proposal_slot])] = object_id_by_candidate[
                            candidates[gt_slot]
                        ]
                active_track_ids = tracked_ids[source_row]
                active_object_ids = np.asarray(
                    [identity_by_track.get(int(track_id), -1) for track_id in active_track_ids], dtype=np.int32
                )
                targets = select_role_slot_targets(
                    role_object_ids[latest_row],
                    role_valid[latest_row],
                    active_object_ids,
                    tracked_visible[source_row],
                    tracked_geometry[source_row],
                    active_track_ids,
                )
                arrays["source_rows"][output_row] = source_row
                arrays["split_ids"][output_row] = legacy_split_ids[source_row]
                arrays["task_indices"][output_row] = legacy_task_indices[source_row]
                arrays["role_slot_targets"][output_row] = targets
                if frame:
                    arrays["previous_actions"][output_row] = np.asarray(actions[frame - 1], dtype=np.float32)
                    arrays["previous_action_valid"][output_row] = True
                required_roles += int(role_valid[latest_row].sum())
                observable_roles += int(((targets < NULL_SLOT) & role_valid[latest_row]).sum())

    output_dir.mkdir(parents=True, exist_ok=False)
    files: dict[str, dict[str, Any]] = {}
    for name, (filename, dtype, tail_shape) in ARRAY_SPECS.items():
        array = arrays[name]
        expected = (row_count, *tail_shape)
        if array.shape != expected or array.dtype != dtype:
            raise ValueError(f"Progress-query index produced invalid {name}: {array.shape}/{array.dtype}")
        path = output_dir / filename
        np.save(path, array, allow_pickle=False)
        files[filename] = {"dtype": dtype.name, "shape": list(expected), "sha256": file_sha256(path)}
    report = {
        "status": "PASS",
        "format_version": FORMAT_VERSION,
        "rows": row_count,
        "manifest_eligible_episodes": EXPECTED_ELIGIBLE_EPISODES,
        "selected_episodes": len(selected_episode_indices),
        "excluded_episodes": exclusion_records,
        "excluded_rows": len(sidecar.sample_ids) - row_count,
        "legacy_manifest_sha256": legacy_manifest,
        "manifest_sha256": file_sha256(manifest_path),
        "progress_sidecar_report_sha256": file_sha256(sidecar.directory / "report.json"),
        "proprio_sha256": file_sha256(proprio_path),
        "tracked_slots_sha256": file_sha256(tracked_slots_path),
        "proposal_track_ids_sha256": file_sha256(proposal_track_ids_path),
        "gt_assignments_sha256": file_sha256(gt_assignments_path),
        "cohort_exclusions_sha256": file_sha256(cohort_exclusions_path),
        "required_role_rows": required_roles,
        "observable_role_rows": observable_roles,
        "role_observation_rate": observable_roles / required_roles,
        "null_slot": NULL_SLOT,
        "future_frame_inputs": False,
        "files": files,
    }
    (output_dir / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return ProgressQueryIndex(output_dir, sidecar=sidecar)
