import numpy as np
import pytest

from openpi.training.progress_query import NULL_SLOT
from openpi.training.progress_query_index import require_legacy_episode_coverage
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


def test_legacy_episode_coverage_lists_every_missing_episode():
    episodes = [
        {"suite": "libero_goal_oc", "episode_id": 30},
        {"suite": "libero_goal_oc", "episode_id": 39},
        {"suite": "libero_object_oc", "episode_id": 361},
    ]
    with pytest.raises(ValueError, match="libero_goal_oc/0030.*libero_goal_oc/0039.*libero_object_oc/0361"):
        require_legacy_episode_coverage(episodes, ["libero_goal_oc/0001"])
