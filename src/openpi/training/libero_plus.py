"""Lazy LIBERO+ HDF5 index and dataset.

The large LIBERO+ shards stay on disk.  Index construction reads only HDF5
group metadata and the small JSON annotation files; sample reads open one HDF5
dataset and slice the requested frame on demand.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import pathlib
from typing import Any

import h5py
import numpy as np
import torch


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
    source_fingerprint: str

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> LiberoPlusIndexEntry:
        return self.entries[index]

    def save(self, path: str | pathlib.Path) -> None:
        payload = {
            "version": 1,
            "root": self.root,
            "action_horizon": self.action_horizon,
            "history_frames": self.history_frames,
            "max_objects": self.max_objects,
            "source_fingerprint": self.source_fingerprint,
            "entries": [dataclasses.asdict(entry) for entry in self.entries],
        }
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")))

    @classmethod
    def load(cls, path: str | pathlib.Path) -> LiberoPlusIndex:
        payload = json.loads(pathlib.Path(path).read_text())
        if payload.get("version") != 1:
            raise ValueError(f"Unsupported LIBERO+ index version: {payload.get('version')}")
        return cls(
            entries=tuple(LiberoPlusIndexEntry(**entry) for entry in payload["entries"]),
            root=payload["root"],
            action_horizon=int(payload["action_horizon"]),
            history_frames=int(payload["history_frames"]),
            max_objects=int(payload["max_objects"]),
            source_fingerprint=payload["source_fingerprint"],
        )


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

    def __init__(self, index: LiberoPlusIndex | str | pathlib.Path, *, max_objects: int | None = None):
        self.index = LiberoPlusIndex.load(index) if not isinstance(index, LiberoPlusIndex) else index
        self.max_objects = self.index.max_objects if max_objects is None else max_objects
        self._handles: dict[str, h5py.File] = {}
        self._metainfo: dict[str, dict[str, Any]] = {}

    def __len__(self) -> int:
        return len(self.index)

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
        entry = self.index[index]
        shard, metainfo = self._open(entry)
        demo = shard[f"data/{entry.demo}"]
        task_info = metainfo[entry.task][entry.demo]
        frame = entry.frame
        history_indices = np.clip(
            np.arange(frame - self.index.history_frames + 1, frame + 1),
            0,
            entry.num_frames - 1,
        ).astype(np.int64)
        base = np.asarray(demo["obs/agentview_rgb"][frame])
        wrist = np.asarray(demo["obs/eye_in_hand_rgb"][frame])
        # h5py requires strictly increasing fancy indices; repeated clamped
        # indices are valid for early frames, so gather them explicitly.
        base_history = np.stack([np.asarray(demo["obs/agentview_rgb"][int(i)]) for i in history_indices])
        wrist_history = np.stack([np.asarray(demo["obs/eye_in_hand_rgb"][int(i)]) for i in history_indices])
        state = np.concatenate(
            [np.asarray(demo["obs/ee_states"][frame]), np.asarray(demo["obs/gripper_states"][frame])], axis=-1
        ).astype(np.float32)
        actions = np.asarray(demo["actions"][frame : frame + self.index.action_horizon], dtype=np.float32)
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

        return {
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
            "image_history": {
                "base_0_rgb": base_history,
                "left_wrist_0_rgb": wrist_history,
            },
            "sample_id": f"{entry.suite}/{entry.task}/{entry.demo}/{frame}",
        }
