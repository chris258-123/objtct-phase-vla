import numpy as np

from openpi.training.causal_slot_tracker import CausalSlotTracker


def _geometry(x: float) -> np.ndarray:
    value = np.zeros(8, dtype=np.float32)
    value[:4] = (x, 0.5, 0.2, 0.2)
    value[5] = 0.9
    return value


def test_tracker_keeps_identity_when_detection_order_changes():
    tracker = CausalSlotTracker(max_slots=4, max_age=2)
    first = tracker.update(
        np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        np.asarray([_geometry(0.2), _geometry(0.8)]),
    )
    second = tracker.update(
        np.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32),
        np.asarray([_geometry(0.79), _geometry(0.21)]),
    )
    np.testing.assert_array_equal(first.mask, second.mask)
    np.testing.assert_allclose(second.features[:2], first.features[:2])
    np.testing.assert_allclose(second.geometry[:2, 0], [0.21, 0.79])


def test_tracker_retains_only_through_max_age_and_reset_clears_state():
    tracker = CausalSlotTracker(max_slots=2, max_age=2)
    tracker.update(np.asarray([[1.0, 0.0]], dtype=np.float32), np.asarray([_geometry(0.2)]))
    empty_features = np.empty((0, 2), dtype=np.float32)
    empty_geometry = np.empty((0, 8), dtype=np.float32)
    assert tracker.update(empty_features, empty_geometry).mask[0]
    assert tracker.update(empty_features, empty_geometry).mask[0]
    assert not tracker.update(empty_features, empty_geometry).mask.any()
    tracker.reset()
    reset = tracker.update(np.asarray([[0.0, 1.0]], dtype=np.float32), np.asarray([_geometry(0.8)]))
    np.testing.assert_allclose(reset.features[0], [0.0, 1.0])
    assert reset.source_age[0] == 0


def test_tracker_is_causal_under_future_mutation():
    left = CausalSlotTracker(max_slots=2, max_age=2)
    right = CausalSlotTracker(max_slots=2, max_age=2)
    prefix_features = np.asarray([[1.0, 0.0]], dtype=np.float32)
    prefix_geometry = np.asarray([_geometry(0.4)])
    left_prefix = left.update(prefix_features, prefix_geometry)
    right_prefix = right.update(prefix_features, prefix_geometry)
    right.update(np.asarray([[0.0, 1.0]], dtype=np.float32), np.asarray([_geometry(0.9)]))
    np.testing.assert_array_equal(left_prefix.mask, right_prefix.mask)
    np.testing.assert_allclose(left_prefix.features, right_prefix.features)
    np.testing.assert_allclose(left_prefix.geometry, right_prefix.geometry)
