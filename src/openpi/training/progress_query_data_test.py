from pathlib import Path

import numpy as np
import pytest

from openpi.training.progress_query_data import aggregate_query_transitions
from openpi.training.progress_query_data import authenticate_frozen_feature_files
from openpi.training.progress_query_data import causal_history_rows
from openpi.training.progress_query_data import fixed_query_positions
from openpi.training.progress_query_data import gather_tracked_slot_features
from openpi.training.progress_sidecar import file_sha256


def test_fixed_queries_use_right_aligned_causal_history():
    source_rows = np.arange(20, 31, dtype=np.int64)
    positions = fixed_query_positions(np.arange(11, dtype=np.int32), 5)
    rows, valid = causal_history_rows(source_rows, positions, history=4)
    assert positions.tolist() == [0, 5, 10]
    assert rows.tolist() == [[-1, -1, -1, 20], [22, 23, 24, 25], [27, 28, 29, 30]]
    assert valid.tolist() == [
        [False, False, False, True],
        [True, True, True, True],
        [True, True, True, True],
    ]


def test_transition_target_covers_the_fixed_query_interval():
    transition = np.asarray([False, False, True, False, False, False, True, False, False, False, False])
    queries = np.asarray([0, 5, 10])
    assert aggregate_query_transitions(transition, queries).tolist() == [False, True, True]


def test_tracked_slot_gather_is_causal_and_zero_padded():
    learned = np.arange(4 * 16 * 2, dtype=np.float32).reshape(4, 16, 2)
    sources = np.full((2, 16), -1, dtype=np.int64)
    mask = np.zeros((2, 16), dtype=np.bool_)
    sources[0, :2] = [0, 17]
    sources[1, 0] = 35
    mask[0, :2] = True
    mask[1, 0] = True
    gathered = gather_tracked_slot_features(learned, sources, mask, np.asarray([1, 2]))
    np.testing.assert_array_equal(gathered[0, 0], learned.reshape(-1, 2)[0])
    np.testing.assert_array_equal(gathered[0, 1], learned.reshape(-1, 2)[17])
    assert np.all(gathered[~mask] == 0)


def test_tracked_slot_gather_rejects_future_memory():
    learned = np.zeros((4, 16, 2), dtype=np.float32)
    sources = np.full((1, 16), -1, dtype=np.int64)
    mask = np.zeros((1, 16), dtype=np.bool_)
    sources[0, 0] = 32
    mask[0, 0] = True
    with pytest.raises(ValueError, match="future-frame"):
        gather_tracked_slot_features(learned, sources, mask, np.asarray([1]))


@pytest.mark.parametrize("tampered", ["visual_features", "language_features"])
def test_frozen_feature_summary_rejects_hash_mismatch(tmp_path: Path, tampered: str) -> None:
    paths = {
        "visual_features": tmp_path / "visual_features.float16.npy",
        "language_features": tmp_path / "language_features.float16.npy",
    }
    for name, path in paths.items():
        path.write_bytes(name.encode())
    report = {
        "status": "PASS",
        **{f"{name}_sha256": file_sha256(path) for name, path in paths.items()},
    }
    assert authenticate_frozen_feature_files(report, paths["visual_features"], paths["language_features"]) == {
        name: file_sha256(path) for name, path in paths.items()
    }

    paths[tampered].write_bytes(b"tampered")
    with pytest.raises(ValueError, match=tampered):
        authenticate_frozen_feature_files(report, paths["visual_features"], paths["language_features"])
