"""Deterministic sample-ID lookup for frozen POR inference inputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np

PorSplit = Literal["train", "validation", "test"]
SPLIT_IDS: dict[PorSplit, int] = {"train": 0, "validation": 1, "test": 2}


class PorSidecar:
    """Read-only, mmap-backed POR arrays keyed by ``suite/task/demo/frame``."""

    def __init__(self, directory: str | Path):
        self.directory = Path(directory).expanduser().resolve()
        self.report = json.loads((self.directory / "report.json").read_text(encoding="utf-8"))
        if self.report.get("status") != "PASS":
            raise ValueError(f"POR sidecar is not released: {self.report.get('status')!r}")
        self.sample_ids = tuple((self.directory / "sample_ids.txt").read_text(encoding="utf-8").splitlines())
        if len(self.sample_ids) != len(set(self.sample_ids)):
            raise ValueError("POR sidecar sample IDs are not unique")
        if len(self.sample_ids) != int(self.report["rows"]):
            raise ValueError("POR sidecar row count differs from report")
        self.row_by_sample_id = {sample_id: row for row, sample_id in enumerate(self.sample_ids)}
        self._arrays: dict[str, np.ndarray] | None = None
        self._open_arrays()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_arrays"] = None
        return state

    def _open_arrays(self) -> dict[str, np.ndarray]:
        if self._arrays is not None:
            return self._arrays
        files = {
            "por_visual_slots": "visual_slots.float16.npy",
            "por_geometry": "proposal_geometry.float16.npy",
            "por_router_probabilities": "router_probabilities.float16.npy",
            "por_phase_probabilities": "phase_probabilities.float16.npy",
            "por_proposal_mask": "proposal_mask.bool.npy",
            "split_ids": "split_ids.uint8.npy",
        }
        arrays = {name: np.load(self.directory / filename, mmap_mode="r") for name, filename in files.items()}
        rows = len(self.sample_ids)
        expected_shapes = {
            "por_visual_slots": (rows, 16, 2048),
            "por_geometry": (rows, 16, 8),
            "por_router_probabilities": (rows, 16),
            "por_phase_probabilities": (rows, 4),
            "por_proposal_mask": (rows, 16),
            "split_ids": (rows,),
        }
        for name, expected in expected_shapes.items():
            if arrays[name].shape != expected:
                raise ValueError(f"POR sidecar {name} shape {arrays[name].shape} != {expected}")
        if arrays["por_proposal_mask"].dtype != np.bool_:
            raise ValueError("POR proposal mask must be bool")
        if arrays["split_ids"].dtype != np.uint8:
            raise ValueError("POR split IDs must be uint8")
        self._arrays = arrays
        return arrays

    def has(self, sample_id: str, split: PorSplit | None = None) -> bool:
        row = self.row_by_sample_id.get(sample_id)
        if row is None:
            return False
        if split is None:
            return True
        return int(self._open_arrays()["split_ids"][row]) == SPLIT_IDS[split]

    def lookup(self, sample_id: str) -> dict[str, np.ndarray]:
        try:
            row = self.row_by_sample_id[sample_id]
        except KeyError as error:
            raise KeyError(f"LIBERO+ sample has no POR sidecar row: {sample_id}") from error
        arrays = self._open_arrays()
        return {
            name: np.asarray(arrays[name][row])
            for name in (
                "por_visual_slots",
                "por_geometry",
                "por_router_probabilities",
                "por_phase_probabilities",
                "por_proposal_mask",
            )
        }
