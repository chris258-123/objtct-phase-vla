import json

import numpy as np
import pytest

from openpi.training.phase_only_sidecar import PhaseOnlySidecar


def _write_sidecar(path):
    np.save(path / "phase_probabilities.float16.npy", np.full((3, 4), 0.25, dtype=np.float16))
    np.save(path / "split_ids.uint8.npy", np.asarray([0, 1, 2], dtype=np.uint8))
    (path / "sample_ids.txt").write_text("suite/task/demo_0/0\nsuite/task/demo_0/1\nsuite/task/demo_0/2\n")
    (path / "report.json").write_text(json.dumps({"status": "PASS", "rows": 3}))


def test_phase_only_sidecar_contains_only_phase_inputs(tmp_path):
    _write_sidecar(tmp_path)
    sidecar = PhaseOnlySidecar(tmp_path)
    assert sidecar.has("suite/task/demo_0/0", "train")
    assert not sidecar.has("suite/task/demo_0/0", "validation")
    assert list(sidecar.lookup("suite/task/demo_0/2")) == ["por_phase_probabilities"]


def test_phase_only_sidecar_rejects_duplicate_ids(tmp_path):
    _write_sidecar(tmp_path)
    (tmp_path / "sample_ids.txt").write_text("same\nsame\nthird\n")
    with pytest.raises(ValueError, match="not unique"):
        PhaseOnlySidecar(tmp_path)
