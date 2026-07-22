import numpy as np
import pytest

from openpi.training.progress_query import NULL_SLOT
from openpi.training.progress_query_index import select_role_slot_targets
from openpi.training.progress_query_index import select_training_cohort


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


def test_training_cohort_accepts_only_exact_explicit_tracker_gaps():
    episodes = [
        {"suite": "libero_goal_oc", "episode_id": 30},
        {"suite": "libero_goal_oc", "episode_id": 39},
        {"suite": "libero_object_oc", "episode_id": 361},
    ]
    exclusions = [
        {"episode": "libero_goal_oc/0030", "reason": "repair"},
        {"episode": "libero_goal_oc/0039", "reason": "repair"},
        {"episode": "libero_object_oc/0361", "reason": "repair"},
    ]
    selected, excluded = select_training_cohort(episodes, [], exclusions)
    assert selected == []
    assert excluded == [record["episode"] for record in exclusions]


def test_training_cohort_rejects_an_unrecorded_tracker_gap():
    episodes = [{"suite": "libero_goal_oc", "episode_id": 30}, {"suite": "libero_goal_oc", "episode_id": 39}]
    exclusions = [{"episode": "libero_goal_oc/0030", "reason": "repair"}]
    with pytest.raises(ValueError, match="differ from explicit cohort exclusions"):
        select_training_cohort(episodes, [], exclusions)
