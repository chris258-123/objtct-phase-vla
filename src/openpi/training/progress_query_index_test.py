import numpy as np
import pytest

from openpi.training.progress_query import NULL_SLOT
from openpi.training.progress_query_index import FORMAT_VERSION
from openpi.training.progress_query_index import require_exact_episode_coverage
from openpi.training.progress_query_index import select_role_slot_targets


def test_query_index_uses_explicit_owner_approved_release_schema():
    assert FORMAT_VERSION == "progress_query_index_v2"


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


def test_episode_coverage_requires_exact_identity_and_order():
    episodes = [
        {"suite": "libero_goal_oc", "episode_id": 30},
        {"suite": "libero_goal_oc", "episode_id": 39},
        {"suite": "libero_object_oc", "episode_id": 361},
    ]
    expected = ["libero_goal_oc/0030", "libero_goal_oc/0039", "libero_object_oc/0361"]
    assert require_exact_episode_coverage(episodes, expected) == expected


@pytest.mark.parametrize(
    "asset_names",
    [
        ["libero_goal_oc/0030"],
        ["libero_goal_oc/0039", "libero_goal_oc/0030"],
        ["libero_goal_oc/0030", "libero_goal_oc/0030"],
        ["libero_goal_oc/0030", "libero_goal_oc/0039", "libero_goal_oc/0040"],
    ],
)
def test_episode_coverage_rejects_gap_reorder_duplicate_or_extra(asset_names):
    episodes = [
        {"suite": "libero_goal_oc", "episode_id": 30},
        {"suite": "libero_goal_oc", "episode_id": 39},
    ]
    with pytest.raises(ValueError, match="exactly cover|duplicate"):
        require_exact_episode_coverage(episodes, asset_names)
