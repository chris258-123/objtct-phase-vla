"""Minimal sample-ID keyed sidecar for Phase-only action controls."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np

PhaseOnlySplit = Literal["train", "validation", "test"]
SPLIT_IDS: dict[PhaseOnlySplit, int] = {"train": 0, "validation": 1, "test": 2}


class PhaseOnlySidecar:
    """Read-only sidecar containing phase probabilities and split IDs only."""

    def __init__(self, directory: str | Path):
        self.directory = Path(directory).expanduser().resolve()
        self.report = json.loads((self.directory / "report.json").read_text(encoding="utf-8"))
        if self.report.get("status") != "PASS":
            raise ValueError(f"Phase-only sidecar is not released: {self.report.get('status')!r}")
        self.sample_ids = tuple((self.directory / "sample_ids.txt").read_text(encoding="utf-8").splitlines())
        if len(self.sample_ids) != len(set(self.sample_ids)):
            raise ValueError("Phase-only sidecar sample IDs are not unique")
        if len(self.sample_ids) != int(self.report["rows"]):
            raise ValueError("Phase-only sidecar row count differs from report")
        self.row_by_sample_id = {sample_id: row for row, sample_id in enumerate(self.sample_ids)}
        self._phase = np.load(self.directory / "phase_probabilities.float16.npy", mmap_mode="r")
        self._split = np.load(self.directory / "split_ids.uint8.npy", mmap_mode="r")
        rows = len(self.sample_ids)
        if self._phase.shape != (rows, 4):
            raise ValueError(f"Phase-only probabilities shape {self._phase.shape} != {(rows, 4)}")
        if self._split.shape != (rows,) or self._split.dtype != np.uint8:
            raise ValueError("Phase-only split IDs must be uint8 with one value per row")

    def has(self, sample_id: str, split: PhaseOnlySplit | None = None) -> bool:
        row = self.row_by_sample_id.get(sample_id)
        if row is None:
            return False
        return split is None or int(self._split[row]) == SPLIT_IDS[split]

    def lookup(self, sample_id: str) -> dict[str, np.ndarray]:
        try:
            row = self.row_by_sample_id[sample_id]
        except KeyError as error:
            raise KeyError(f"LIBERO+ sample has no Phase-only sidecar row: {sample_id}") from error
        return {"por_phase_probabilities": np.asarray(self._phase[row])}
