import json

import numpy as np
import pytest

from openpi.training.por_sidecar import PorSidecar


def _write_sidecar(path):
    rows = 3
    np.save(path / "visual_slots.float16.npy", np.ones((rows, 16, 2048), dtype=np.float16))
    np.save(path / "proposal_geometry.float16.npy", np.ones((rows, 16, 8), dtype=np.float16))
    np.save(path / "router_probabilities.float16.npy", np.full((rows, 16), 1 / 16, dtype=np.float16))
    np.save(path / "phase_probabilities.float16.npy", np.full((rows, 4), 0.25, dtype=np.float16))
    np.save(path / "proposal_mask.bool.npy", np.ones((rows, 16), dtype=np.bool_))
    np.save(path / "split_ids.uint8.npy", np.asarray([0, 1, 2], dtype=np.uint8))
    (path / "sample_ids.txt").write_text("suite/task/demo_0/0\nsuite/task/demo_0/1\nsuite/task/demo_0/2\n")
    (path / "report.json").write_text(json.dumps({"status": "PASS", "rows": rows}))


def test_sidecar_uses_sample_identity_and_frozen_split(tmp_path):
    _write_sidecar(tmp_path)
    sidecar = PorSidecar(tmp_path)
    assert sidecar.has("suite/task/demo_0/0", "train")
    assert not sidecar.has("suite/task/demo_0/0", "validation")
    assert sidecar.lookup("suite/task/demo_0/2")["por_visual_slots"].shape == (16, 2048)
    with pytest.raises(KeyError, match="no POR sidecar row"):
        sidecar.lookup("suite/task/demo_9/0")


def test_sidecar_rejects_duplicate_ids(tmp_path):
    _write_sidecar(tmp_path)
    (tmp_path / "sample_ids.txt").write_text("same\nsame\nthird\n")
    with pytest.raises(ValueError, match="not unique"):
        PorSidecar(tmp_path)
