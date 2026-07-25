"""Lazy LIBERO+ HDF5 index and dataset.

The large LIBERO+ shards stay on disk.  Index construction reads only HDF5
group metadata and the small JSON annotation files; sample reads open one HDF5
dataset and slice the requested frame on demand.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import pathlib
from typing import Any, Literal

import h5py
import numpy as np
import torch

from openpi.training.object_progress_sidecar import ACTION_HORIZON
from openpi.training.object_progress_sidecar import ObjectProgressSidecar
from openpi.training.object_progress_sidecar import ObjectProgressSplit
from openpi.training.phase_only_sidecar import PhaseOnlySidecar
from openpi.training.phase_only_sidecar import PhaseOnlySplit
from openpi.training.por_sidecar import PorSidecar
from openpi.training.por_sidecar import PorSplit

LiberoPlusSplit = Literal["train", "validation", "evaluation"]


@dataclasses.dataclass(frozen=True)
class LiberoPlusIndexEntry:
    suite: str
    task: str
    demo: str
    frame: int
    hdf5_path: str
    metainfo_path: str
    num_frames: int


@dataclasses.dataclass(frozen=True)
class LiberoPlusIndex:
    entries: tuple[LiberoPlusIndexEntry, ...]
    root: str
    action_horizon: int
    history_frames: int
    max_objects: int
    stride: int
    source_fingerprint: str

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> LiberoPlusIndexEntry:
        return self.entries[index]

    def save(self, path: str | pathlib.Path) -> None:
        payload = {
            "version": 2,
            "root": self.root,
            "action_horizon": self.action_horizon,
            "history_frames": self.history_frames,
            "max_objects": self.max_objects,
            "stride": self.stride,
            "source_fingerprint": self.source_fingerprint,
            "entries": [dataclasses.asdict(entry) for entry in self.entries],
        }
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")))

    @classmethod
    def load(cls, path: str | pathlib.Path) -> LiberoPlusIndex:
        payload = json.loads(pathlib.Path(path).read_text())
        if payload.get("version") != 2:
            raise ValueError(f"Unsupported LIBERO+ index version: {payload.get('version')}")
        return cls(
            entries=tuple(LiberoPlusIndexEntry(**entry) for entry in payload["entries"]),
            root=payload["root"],
            action_horizon=int(payload["action_horizon"]),
            history_frames=int(payload["history_frames"]),
            max_objects=int(payload["max_objects"]),
            stride=int(payload["stride"]),
            source_fingerprint=payload["source_fingerprint"],
        )


@dataclasses.dataclass(frozen=True)
class LiberoPlusSplitStratum:
    suite: str
    task: str
    raw_demo_count: int
    eligible_demo_count: int
    short_demo_count: int
    train_demos: tuple[str, ...]
    validation_demos: tuple[str, ...]
    train_window_count: int
    validation_window_count: int
    evaluation_window_count: int


@dataclasses.dataclass(frozen=True)
class LiberoPlusSplitManifest:
    seed: int
    index_source_fingerprint: str
    index_sha256: str
    action_horizon: int
    history_frames: int
    max_objects: int
    stride: int
    manifest_fingerprint: str
    evaluation_fingerprint: str
    train_demo_count: int
    validation_demo_count: int
    train_window_count: int
    validation_window_count: int
    evaluation_window_count: int
    strata: tuple[LiberoPlusSplitStratum, ...]
    evaluation_sample_ids: tuple[str, ...]

    @classmethod
    def load(cls, path: str | pathlib.Path) -> LiberoPlusSplitManifest:
        payload = json.loads(pathlib.Path(path).read_text())
        if payload.get("version") != 1:
            raise ValueError(f"Unsupported LIBERO+ split manifest version: {payload.get('version')}")
        manifest_fingerprint = payload.pop("manifest_fingerprint")
        computed_fingerprint = _json_fingerprint(payload)
        if computed_fingerprint != manifest_fingerprint:
            raise ValueError(
                f"LIBERO+ split manifest fingerprint mismatch: {computed_fingerprint} != {manifest_fingerprint}"
            )
        return cls(
            seed=int(payload["seed"]),
            index_source_fingerprint=payload["index_source_fingerprint"],
            index_sha256=payload["index_sha256"],
            action_horizon=int(payload["action_horizon"]),
            history_frames=int(payload["history_frames"]),
            max_objects=int(payload["max_objects"]),
            stride=int(payload["stride"]),
            manifest_fingerprint=manifest_fingerprint,
            evaluation_fingerprint=payload["evaluation_fingerprint"],
            train_demo_count=int(payload["train_demo_count"]),
            validation_demo_count=int(payload["validation_demo_count"]),
            train_window_count=int(payload["train_window_count"]),
            validation_window_count=int(payload["validation_window_count"]),
            evaluation_window_count=int(payload["evaluation_window_count"]),
            strata=tuple(
                LiberoPlusSplitStratum(
                    **{
                        **stratum,
                        "train_demos": tuple(stratum["train_demos"]),
                        "validation_demos": tuple(stratum["validation_demos"]),
                    }
                )
                for stratum in payload["strata"]
            ),
            evaluation_sample_ids=tuple(payload["evaluation_sample_ids"]),
        )


def _json_fingerprint(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(canonical).hexdigest()


def _file_sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _split_digest(seed: int, *parts: str) -> str:
    return hashlib.sha256("\0".join((str(seed), *parts)).encode()).hexdigest()


def _entry_sample_id(entry: LiberoPlusIndexEntry) -> str:
    return f"{entry.suite}/{entry.task}/{entry.demo}/{entry.frame}"


def build_split_manifest(
    index_path: str | pathlib.Path,
    output: str | pathlib.Path,
    *,
    seed: int = 42,
    validation_fraction: float = 0.10,
    evaluation_size: int = 512,
) -> LiberoPlusSplitManifest:
    """Build the deterministic demo split and stratified evaluation subset."""
    index_path = pathlib.Path(index_path).expanduser().resolve()
    index = LiberoPlusIndex.load(index_path)
    entries_by_stratum: dict[tuple[str, str], list[LiberoPlusIndexEntry]] = {}
    for entry in index.entries:
        entries_by_stratum.setdefault((entry.suite, entry.task), []).append(entry)
    stratum_keys = sorted(entries_by_stratum)
    if evaluation_size < len(stratum_keys):
        raise ValueError("Evaluation size must provide at least one window per suite/task stratum")

    base_quota, extra_quota = divmod(evaluation_size, len(stratum_keys))
    extra_strata = set(sorted(stratum_keys, key=lambda key: _split_digest(seed, "quota", *key))[:extra_quota])
    strata: list[LiberoPlusSplitStratum] = []
    evaluation_sample_ids: list[str] = []
    for suite, task in stratum_keys:
        entries = entries_by_stratum[(suite, task)]
        hdf5_paths = {entry.hdf5_path for entry in entries}
        if len(hdf5_paths) != 1:
            raise ValueError(f"Expected one LIBERO+ shard for {suite}/{task}, found {sorted(hdf5_paths)}")
        with h5py.File(next(iter(hdf5_paths)), "r") as shard:
            raw_demo_lengths = {
                demo: int(shard[f"data/{demo}/actions"].shape[0]) for demo in shard["data"] if demo.startswith("demo_")
            }
        source_eligible_demos = {
            demo for demo, num_frames in raw_demo_lengths.items() if num_frames >= index.action_horizon
        }
        indexed_demos = {entry.demo for entry in entries}
        if source_eligible_demos != indexed_demos:
            raise ValueError(
                f"Index demo membership mismatch for {suite}/{task}: "
                f"source={sorted(source_eligible_demos)}, index={sorted(indexed_demos)}"
            )
        ordered_demos = sorted(indexed_demos, key=lambda demo: _split_digest(seed, suite, task, demo))
        num_validation = max(1, math.ceil(validation_fraction * len(ordered_demos)))
        validation_demos = tuple(ordered_demos[:num_validation])
        train_demos = tuple(ordered_demos[num_validation:])
        validation_set = set(validation_demos)
        train_window_count = sum(entry.demo not in validation_set for entry in entries)
        validation_entries = [entry for entry in entries if entry.demo in validation_set]
        quota = base_quota + ((suite, task) in extra_strata)
        if len(validation_entries) < quota:
            raise ValueError(
                f"Held-out stratum {suite}/{task} has {len(validation_entries)} windows, fewer than quota {quota}"
            )
        entries_by_demo = {
            demo: sorted(
                (entry for entry in validation_entries if entry.demo == demo),
                key=lambda entry: _split_digest(seed, "evaluation", _entry_sample_id(entry)),
            )
            for demo in validation_demos
        }
        selected: list[LiberoPlusIndexEntry] = []
        round_index = 0
        while len(selected) < quota:
            for demo in validation_demos:
                if round_index < len(entries_by_demo[demo]):
                    selected.append(entries_by_demo[demo][round_index])
                    if len(selected) == quota:
                        break
            round_index += 1
        evaluation_sample_ids.extend(_entry_sample_id(entry) for entry in selected)
        strata.append(
            LiberoPlusSplitStratum(
                suite=suite,
                task=task,
                raw_demo_count=len(raw_demo_lengths),
                eligible_demo_count=len(indexed_demos),
                short_demo_count=len(raw_demo_lengths) - len(source_eligible_demos),
                train_demos=train_demos,
                validation_demos=validation_demos,
                train_window_count=train_window_count,
                validation_window_count=len(validation_entries),
                evaluation_window_count=quota,
            )
        )

    evaluation_fingerprint = hashlib.sha256("\n".join(evaluation_sample_ids).encode()).hexdigest()
    payload = {
        "version": 1,
        "seed": seed,
        "validation_fraction": validation_fraction,
        "index_source_fingerprint": index.source_fingerprint,
        "index_sha256": _file_sha256(index_path),
        "action_horizon": index.action_horizon,
        "history_frames": index.history_frames,
        "max_objects": index.max_objects,
        "stride": index.stride,
        "evaluation_fingerprint": evaluation_fingerprint,
        "train_demo_count": sum(len(stratum.train_demos) for stratum in strata),
        "validation_demo_count": sum(len(stratum.validation_demos) for stratum in strata),
        "train_window_count": sum(stratum.train_window_count for stratum in strata),
        "validation_window_count": sum(stratum.validation_window_count for stratum in strata),
        "evaluation_window_count": len(evaluation_sample_ids),
        "strata": [dataclasses.asdict(stratum) for stratum in strata],
        "evaluation_sample_ids": evaluation_sample_ids,
    }
    payload["manifest_fingerprint"] = _json_fingerprint(payload)
    output = pathlib.Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")))
    return LiberoPlusSplitManifest.load(output)


def _source_fingerprint(files: list[pathlib.Path]) -> str:
    digest = hashlib.sha256()
    for path in files:
        stat = path.stat()
        digest.update(str(path).encode())
        digest.update(str(stat.st_size).encode())
        digest.update(str(stat.st_mtime_ns).encode())
    return digest.hexdigest()


def _task_name_from_file(path: pathlib.Path) -> str:
    suffix = "_demo"
    if not path.stem.endswith(suffix):
        raise ValueError(f"LIBERO+ shard does not follow <task>_demo.hdf5: {path}")
    return path.stem[: -len(suffix)]


def build_index(
    root: str | pathlib.Path,
    output: str | pathlib.Path,
    *,
    action_horizon: int = 10,
    history_frames: int = 3,
    max_objects: int = 32,
    stride: int = 1,
) -> LiberoPlusIndex:
    """Build a deterministic frame index without loading image arrays."""
    root = pathlib.Path(root).expanduser().resolve()
    if action_horizon < 1 or history_frames < 1 or max_objects < 1 or stride < 1:
        raise ValueError("action_horizon, history_frames, max_objects, and stride must be positive")
    entries: list[LiberoPlusIndexEntry] = []
    source_files: list[pathlib.Path] = []
    suite_dirs = sorted(path for path in root.iterdir() if path.is_dir() and not path.name.startswith("."))
    if not suite_dirs:
        raise FileNotFoundError(f"No LIBERO+ suite directories found under {root}")
    for suite_dir in suite_dirs:
        metainfo_path = suite_dir / "metainfo.json"
        if not metainfo_path.exists():
            raise FileNotFoundError(f"Missing metainfo.json in {suite_dir}")
        metainfo = json.loads(metainfo_path.read_text())
        source_files.append(metainfo_path)
        for hdf5_path in sorted(suite_dir.glob("*.hdf5")):
            task = _task_name_from_file(hdf5_path)
            if task not in metainfo:
                raise KeyError(f"Task {task!r} from {hdf5_path.name} is absent in {metainfo_path}")
            source_files.append(hdf5_path)
            with h5py.File(hdf5_path, "r") as shard:
                demo_names = sorted(
                    (name for name in shard["data"] if name.startswith("demo_")),
                    key=lambda name: int(name.split("_")[-1]),
                )
                for demo in demo_names:
                    if demo not in metainfo[task]:
                        raise KeyError(f"{task}/{demo} is absent in {metainfo_path}")
                    num_frames = int(shard[f"data/{demo}/actions"].shape[0])
                    if num_frames < action_horizon:
                        continue
                    entries.extend(
                        LiberoPlusIndexEntry(
                            suite=suite_dir.name,
                            task=task,
                            demo=demo,
                            frame=frame,
                            hdf5_path=str(hdf5_path),
                            metainfo_path=str(metainfo_path),
                            num_frames=num_frames,
                        )
                        for frame in range(0, num_frames - action_horizon + 1, stride)
                    )
    index = LiberoPlusIndex(
        entries=tuple(entries),
        root=str(root),
        action_horizon=action_horizon,
        history_frames=history_frames,
        max_objects=max_objects,
        stride=stride,
        source_fingerprint=_source_fingerprint(source_files),
    )
    index.save(output)
    return index


def _annotation_objects(annotation: dict[str, Any]) -> list[tuple[int, str]]:
    objects = []
    for name, value in annotation.items():
        if not isinstance(value, list | tuple) or len(value) != 2:
            raise ValueError(f"Malformed LIBERO+ box annotation for {name!r}: {value!r}")
        object_id, box = value
        if len(box) != 4:
            raise ValueError(f"Malformed xywh box for {name!r}: {box!r}")
        objects.append((int(object_id), str(name)))
    return sorted(objects)


def _is_task_relevant(name: str, task_nouns: list[str]) -> bool:
    return name in task_nouns


class LiberoPlusDataset(torch.utils.data.Dataset):
    """Frame dataset backed by a prebuilt :class:`LiberoPlusIndex`."""

    def __init__(
        self,
        index: LiberoPlusIndex | str | pathlib.Path,
        *,
        max_objects: int | None = None,
        split_manifest: LiberoPlusSplitManifest | str | pathlib.Path | None = None,
        split: LiberoPlusSplit | None = None,
        por_sidecar: PorSidecar | str | pathlib.Path | None = None,
        por_split: PorSplit | None = None,
        por_inputs_only: bool = False,
        phase_only_sidecar: PhaseOnlySidecar | str | pathlib.Path | None = None,
        phase_only_split: PhaseOnlySplit | None = None,
        phase_only_inputs_only: bool = False,
        object_progress_sidecar: ObjectProgressSidecar | str | pathlib.Path | None = None,
        object_progress_split: ObjectProgressSplit | None = None,
        object_progress_inputs_only: bool = False,
        object_progress_annotation_approval_report: str | pathlib.Path | None = None,
        object_progress_query_index_report: str | pathlib.Path | None = None,
    ):
        index_path = None if isinstance(index, LiberoPlusIndex) else pathlib.Path(index)
        self.index = LiberoPlusIndex.load(index_path) if index_path is not None else index
        if max_objects is not None and max_objects != self.index.max_objects:
            raise ValueError(f"LIBERO+ max_objects mismatch: index={self.index.max_objects}, requested={max_objects}")
        self.max_objects = self.index.max_objects
        self.por_sidecar = (
            PorSidecar(por_sidecar)
            if por_sidecar is not None and not isinstance(por_sidecar, PorSidecar)
            else por_sidecar
        )
        if self.por_sidecar is not None and split is not None:
            raise ValueError("POR uses its frozen Phase split; do not also provide a LIBERO+ split")
        if (self.por_sidecar is None) != (por_split is None):
            raise ValueError("por_sidecar and por_split must be provided together")
        if por_inputs_only and self.por_sidecar is None:
            raise ValueError("por_inputs_only requires a POR sidecar")
        self.por_inputs_only = por_inputs_only
        self.phase_only_sidecar = (
            PhaseOnlySidecar(phase_only_sidecar)
            if phase_only_sidecar is not None and not isinstance(phase_only_sidecar, PhaseOnlySidecar)
            else phase_only_sidecar
        )
        if self.por_sidecar is not None and self.phase_only_sidecar is not None:
            raise ValueError("POR and phase-only sidecars are mutually exclusive")
        if self.phase_only_sidecar is not None and split is not None:
            raise ValueError("Phase-only sidecar uses its frozen split; do not also provide a LIBERO+ split")
        if (self.phase_only_sidecar is None) != (phase_only_split is None):
            raise ValueError("phase_only_sidecar and phase_only_split must be provided together")
        if phase_only_inputs_only and self.phase_only_sidecar is None:
            raise ValueError("phase_only_inputs_only requires a phase-only sidecar")
        self.phase_only_inputs_only = phase_only_inputs_only
        if object_progress_sidecar is not None and (
            object_progress_annotation_approval_report is None or object_progress_query_index_report is None
        ):
            raise ValueError("Object-progress sidecar requires annotation approval and progress-query index reports")
        self.object_progress_sidecar = (
            ObjectProgressSidecar(
                object_progress_sidecar,
                annotation_approval_report=object_progress_annotation_approval_report,
                progress_query_index_report=object_progress_query_index_report,
            )
            if object_progress_sidecar is not None and not isinstance(object_progress_sidecar, ObjectProgressSidecar)
            else object_progress_sidecar
        )
        sidecars = (self.por_sidecar, self.phase_only_sidecar, self.object_progress_sidecar)
        if sum(sidecar is not None for sidecar in sidecars) > 1:
            raise ValueError("POR, phase-only, and object-progress sidecars are mutually exclusive")
        if self.object_progress_sidecar is not None and split is not None:
            raise ValueError("Object-progress sidecar uses its frozen split; do not also provide a LIBERO+ split")
        if self.object_progress_sidecar is None and object_progress_split is not None:
            raise ValueError("object_progress_split requires an object-progress sidecar")
        object_progress_episode_allowlist: set[str] | None = None
        if self.object_progress_sidecar is not None:
            if not object_progress_inputs_only:
                raise ValueError("Object-progress sidecar requires inputs-only training")
            if index_path is None:
                raise ValueError("Object-progress sidecar requires an authenticated LIBERO+ index file")
            if self.index.action_horizon != ACTION_HORIZON:
                raise ValueError(f"Object-progress LIBERO+ action_horizon must be exactly {ACTION_HORIZON}")
            self.object_progress_sidecar.validate_libero_plus_index(
                self.index.entries,
                index_sha256=_file_sha256(index_path),
                source_fingerprint=self.index.source_fingerprint,
                action_horizon=self.index.action_horizon,
            )
            if object_progress_split is None:
                index_episodes = {f"{entry.suite}/{entry.task}/{entry.demo}" for entry in self.index.entries}
                sidecar_episodes = {
                    sample_id.rsplit("/", 1)[0] for sample_id in self.object_progress_sidecar.sample_ids
                }
                extra_episodes = sidecar_episodes - index_episodes
                if extra_episodes:
                    raise ValueError(
                        "Object-progress sidecar contains episodes absent from the authenticated LIBERO+ index: "
                        f"{len(extra_episodes)} extra"
                    )
                object_progress_episode_allowlist = sidecar_episodes
        elif object_progress_inputs_only:
            raise ValueError("object_progress_inputs_only requires an object-progress sidecar")
        if self.object_progress_sidecar is None and (
            object_progress_annotation_approval_report is not None or object_progress_query_index_report is not None
        ):
            raise ValueError("Object-progress release reports require an object-progress sidecar")
        self.object_progress_inputs_only = object_progress_inputs_only
        manifest = (
            LiberoPlusSplitManifest.load(split_manifest)
            if split_manifest is not None and not isinstance(split_manifest, LiberoPlusSplitManifest)
            else split_manifest
        )
        if split is None:
            self.entries = self.index.entries
            if object_progress_episode_allowlist is not None:
                self.entries = tuple(
                    entry
                    for entry in self.index.entries
                    if f"{entry.suite}/{entry.task}/{entry.demo}" in object_progress_episode_allowlist
                )
                entry_sample_ids = {_entry_sample_id(entry) for entry in self.entries}
                sidecar_sample_ids = set(self.object_progress_sidecar.sample_ids)
                uncovered_sample_ids = sidecar_sample_ids - entry_sample_ids
                if uncovered_sample_ids:
                    raise ValueError(
                        "Object-progress sidecar sample coverage is incomplete after episode filtering: "
                        f"{len(uncovered_sample_ids)} samples missing"
                    )
        else:
            if split not in ("train", "validation", "evaluation"):
                raise ValueError(f"Unsupported LIBERO+ split: {split}")
            if manifest is None:
                raise ValueError(f"LIBERO+ split {split!r} requires a split manifest")
            if manifest.index_source_fingerprint != self.index.source_fingerprint:
                raise ValueError(
                    "LIBERO+ index fingerprint does not match split manifest: "
                    f"{self.index.source_fingerprint} != {manifest.index_source_fingerprint}"
                )
            if index_path is not None and manifest.index_sha256 != _file_sha256(index_path):
                raise ValueError("LIBERO+ index file SHA256 does not match split manifest")
            index_contract = (
                self.index.action_horizon,
                self.index.history_frames,
                self.index.max_objects,
                self.index.stride,
            )
            manifest_contract = (
                manifest.action_horizon,
                manifest.history_frames,
                manifest.max_objects,
                manifest.stride,
            )
            if index_contract != manifest_contract:
                raise ValueError(
                    f"LIBERO+ index contract does not match split manifest: {index_contract} != {manifest_contract}"
                )
            if split == "evaluation":
                entry_by_id = {_entry_sample_id(entry): entry for entry in self.index.entries}
                self.entries = tuple(entry_by_id[sample_id] for sample_id in manifest.evaluation_sample_ids)
            else:
                demo_membership = {
                    (stratum.suite, stratum.task, demo)
                    for stratum in manifest.strata
                    for demo in (stratum.train_demos if split == "train" else stratum.validation_demos)
                }
                self.entries = tuple(
                    entry for entry in self.index.entries if (entry.suite, entry.task, entry.demo) in demo_membership
                )
        if self.por_sidecar is not None:
            assert por_split is not None
            self.entries = tuple(
                entry for entry in self.entries if self.por_sidecar.has(_entry_sample_id(entry), por_split)
            )
            if not self.entries:
                raise ValueError(f"POR split {por_split!r} has no action-eligible LIBERO+ samples")
        if self.phase_only_sidecar is not None:
            assert phase_only_split is not None
            self.entries = tuple(
                entry
                for entry in self.entries
                if self.phase_only_sidecar.has(_entry_sample_id(entry), phase_only_split)
            )
            if not self.entries:
                raise ValueError(f"Phase-only split {phase_only_split!r} has no action-eligible LIBERO+ samples")
        if self.object_progress_sidecar is not None:
            self.entries = tuple(
                entry
                for entry in self.entries
                if self.object_progress_sidecar.has(_entry_sample_id(entry), object_progress_split)
            )
            if not self.entries:
                raise ValueError(
                    f"Object-progress split {object_progress_split!r} has no action-eligible LIBERO+ samples"
                )
        self._handles: dict[str, h5py.File] = {}
        self._metainfo: dict[str, dict[str, Any]] = {}

    def __len__(self) -> int:
        return len(self.entries)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_handles"] = {}
        state["_metainfo"] = {}
        return state

    def _open(self, entry: LiberoPlusIndexEntry) -> tuple[h5py.File, dict[str, Any]]:
        if entry.hdf5_path not in self._handles:
            self._handles[entry.hdf5_path] = h5py.File(entry.hdf5_path, "r")
        if entry.metainfo_path not in self._metainfo:
            self._metainfo[entry.metainfo_path] = json.loads(pathlib.Path(entry.metainfo_path).read_text())
        return self._handles[entry.hdf5_path], self._metainfo[entry.metainfo_path]

    def __getitem__(self, index: int) -> dict[str, Any]:
        entry = self.entries[index]
        shard, metainfo = self._open(entry)
        demo = shard[f"data/{entry.demo}"]
        task_info = metainfo[entry.task][entry.demo]
        frame = entry.frame
        unclipped_history_indices = np.arange(frame - self.index.history_frames + 1, frame + 1)
        history_indices = np.clip(
            unclipped_history_indices,
            0,
            entry.num_frames - 1,
        ).astype(np.int64)
        base = np.asarray(demo["obs/agentview_rgb"][frame])
        wrist = np.asarray(demo["obs/eye_in_hand_rgb"][frame])
        # h5py requires strictly increasing fancy indices; repeated clamped
        # indices are valid for early frames, so gather them explicitly.
        base_history = np.stack([np.asarray(demo["obs/agentview_rgb"][int(i)]) for i in history_indices])
        wrist_history = np.stack([np.asarray(demo["obs/eye_in_hand_rgb"][int(i)]) for i in history_indices])
        # Phase-only action controls use the released orientation protocol from
        # Phase Query: horizontal flip before OpenPI image preprocessing. Keep
        # the legacy POR path untouched so old artifacts remain reproducible.
        if self.phase_only_sidecar is not None or self.object_progress_sidecar is not None:
            base = np.flip(base, axis=1).copy()
            wrist = np.flip(wrist, axis=1).copy()
            base_history = np.flip(base_history, axis=2).copy()
            wrist_history = np.flip(wrist_history, axis=2).copy()
        state = np.concatenate(
            [np.asarray(demo["obs/ee_states"][frame]), np.asarray(demo["obs/gripper_states"][frame])], axis=-1
        ).astype(np.float32)
        actions = np.asarray(demo["actions"][frame : frame + self.index.action_horizon], dtype=np.float32)
        sample_id = f"{entry.suite}/{entry.task}/{entry.demo}/{frame}"
        if self.por_inputs_only or self.phase_only_inputs_only or self.object_progress_inputs_only:
            result = {
                "observation/image": base,
                "observation/wrist_image": wrist,
                "observation/state": state,
                "actions": actions,
                "prompt": task_info["task_description"],
                "sample_id": sample_id,
            }
            sidecar = self.por_sidecar or self.phase_only_sidecar or self.object_progress_sidecar
            assert sidecar is not None
            result.update(sidecar.lookup(sample_id))
            return result
        segmentation_history = np.stack(
            [
                np.stack(
                    [
                        np.asarray(demo["obs/agentview_seg"][int(i)]),
                        np.asarray(demo["obs/eye_in_hand_seg"][int(i)]),
                    ],
                    axis=0,
                )
                for i in history_indices
            ],
            axis=0,
        )
        structural_domain_valid = np.broadcast_to(
            (unclipped_history_indices >= 0)[:, None],
            (self.index.history_frames, 2),
        ).copy()
        history_images = (base_history, wrist_history)
        for history_offset in range(self.index.history_frames):
            for view_index in range(2):
                segmentation = segmentation_history[history_offset, view_index]
                structural_domain_valid[history_offset, view_index] &= (
                    np.all(np.isfinite(segmentation))
                    and np.all(segmentation == np.rint(segmentation))
                    and np.all(segmentation >= 0)
                    and segmentation.shape == history_images[view_index][history_offset].shape[:2]
                )
        segmentations = {
            "base_0_rgb": segmentation_history[-1, 0],
            "left_wrist_0_rgb": segmentation_history[-1, 1],
        }

        view_annotations = (task_info["exo_boxes"], task_info["ego_boxes"])
        object_names: list[tuple[int, str]] = []
        for history_index in history_indices:
            for view in view_annotations:
                object_names.extend(_annotation_objects(view[int(history_index)]))
        task_nouns = [str(noun) for noun in task_info.get("task_nouns", [])]
        object_names = sorted(
            set(object_names),
            key=lambda item: (not _is_task_relevant(item[1], task_nouns), item[0], item[1]),
        )[: self.max_objects]
        boxes = np.zeros((self.index.history_frames, 2, self.max_objects, 4), dtype=np.float32)
        masks = np.zeros((self.index.history_frames, 2, self.max_objects), dtype=np.bool_)
        object_ids = np.zeros((self.index.history_frames, 2, self.max_objects), dtype=np.int32)
        object_relevance = np.zeros((self.index.history_frames, 2, self.max_objects), dtype=np.bool_)
        object_mask_valid = np.zeros((self.index.history_frames, 2, self.max_objects), dtype=np.bool_)
        for history_offset, history_index in enumerate(history_indices):
            for view_index, view in enumerate(view_annotations):
                annotation = view[int(history_index)]
                for object_index, (object_id, name) in enumerate(object_names):
                    if name not in annotation or int(annotation[name][0]) != object_id:
                        continue
                    boxes[history_offset, view_index, object_index] = np.asarray(annotation[name][1], dtype=np.float32)
                    masks[history_offset, view_index, object_index] = True
                    object_ids[history_offset, view_index, object_index] = object_id
                    object_relevance[history_offset, view_index, object_index] = _is_task_relevant(name, task_nouns)
                    object_mask_valid[history_offset, view_index, object_index] = np.any(
                        segmentation_history[history_offset, view_index] == object_id
                    )

        result = {
            "observation/image": base,
            "observation/wrist_image": wrist,
            "observation/state": state,
            "actions": actions,
            "prompt": task_info["task_description"],
            "object_boxes": boxes,
            "object_masks": masks,
            "object_ids": object_ids,
            "object_relevance": object_relevance,
            "object_mask_valid": object_mask_valid,
            "segmentations": segmentations,
            "segmentation_history": segmentation_history,
            "structural_domain_valid": structural_domain_valid,
            "image_history": {
                "base_0_rgb": base_history,
                "left_wrist_0_rgb": wrist_history,
            },
            "sample_id": sample_id,
        }
        if self.por_sidecar is not None:
            result.update(self.por_sidecar.lookup(sample_id))
        if self.phase_only_sidecar is not None:
            result.update(self.phase_only_sidecar.lookup(sample_id))
        if self.object_progress_sidecar is not None:
            result.update(self.object_progress_sidecar.lookup(sample_id))
        return result
