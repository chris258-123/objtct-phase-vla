import numpy as np

from openpi.training.progress_query import NULL_SLOT
from openpi.training.progress_query_index import select_role_slot_targets


def test_role_slot_targets_use_persistent_object_ids():
    targets = select_role_slot_targets(
        role_object_ids=np.asarray([70, 40, -1], dtype=np.int32),
        role_valid=np.asarray([True, True, False]),
        active_object_ids=np.asarray([40, 70, -1, 70], dtype=np.int32),
        current_visible=np.asarray([True, False, False, True]),
        geometry=np.asarray(
            [
                [0, 0, 0, 0, 0, 1, 1, 0],
                [0, 0, 0, 0, 0, 1, 0, 0.25],
                [0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 1, 1, 0],
            ],
            dtype=np.float32,
        ),
        track_ids=np.asarray([4, 8, -1, 9], dtype=np.int32),
    )
    assert targets.tolist() == [3, 0, NULL_SLOT]


def test_role_slot_targets_emit_null_when_tracker_has_no_identity():
    targets = select_role_slot_targets(
        role_object_ids=np.asarray([70, 40, -1], dtype=np.int32),
        role_valid=np.asarray([True, True, False]),
        active_object_ids=np.asarray([40, -1, -1, -1], dtype=np.int32),
        current_visible=np.asarray([True, False, False, False]),
        geometry=np.zeros((4, 8), dtype=np.float32),
        track_ids=np.asarray([4, -1, -1, -1], dtype=np.int32),
    )
    assert targets.tolist() == [NULL_SLOT, 0, NULL_SLOT]
