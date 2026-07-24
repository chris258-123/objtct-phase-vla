from __future__ import annotations

import numpy as np
import pytest
import torch

from openpi.training.causal_slot_tracker import CausalSlotTracker
from openpi.training.object_progress_online import FEATURE_DIM
from openpi.training.object_progress_online import HISTORY
from openpi.training.object_progress_online import MAX_SLOTS
from openpi.training.object_progress_online import OnlineObjectProgressEngine
from openpi.training.object_progress_online import OnlineProgressInputs
from openpi.training.object_progress_online import ProgressNormalization
from openpi.training.progress_query import ObjectProgressQuery
from openpi.training.progress_query import ProgressQueryConfig


def _normalization() -> ProgressNormalization:
    return ProgressNormalization.from_payload(
        {
            "proprio_mean": np.zeros(8, dtype=np.float32),
            "proprio_std": np.ones(8, dtype=np.float32),
            "action_mean": np.zeros(7, dtype=np.float32),
            "action_std": np.ones(7, dtype=np.float32),
            "geometry_mean": np.zeros(8, dtype=np.float32),
            "geometry_std": np.ones(8, dtype=np.float32),
        }
    )


def _model() -> ObjectProgressQuery:
    torch.manual_seed(4)
    return ObjectProgressQuery(ProgressQueryConfig(dropout=0.0)).eval()


def _engine(model: ObjectProgressQuery | None = None) -> OnlineObjectProgressEngine:
    return OnlineObjectProgressEngine(_model() if model is None else model, _normalization(), device="cpu")


def _inputs(
    seed: int,
    *,
    previous_action: np.ndarray | None = None,
    previous_action_valid: bool = False,
) -> OnlineProgressInputs:
    rng = np.random.default_rng(seed)
    proposal_features = rng.normal(size=(2, FEATURE_DIM)).astype(np.float32)
    proposal_geometry = np.asarray(
        [
            [0.25, 0.25, 0.2, 0.2, 0.9, 0.1, 0.1, 0.0],
            [0.70, 0.65, 0.15, 0.25, 0.8, 0.2, 0.2, 0.0],
        ],
        dtype=np.float32,
    )
    return OnlineProgressInputs(
        visual_history=rng.normal(size=(HISTORY, 2, FEATURE_DIM)).astype(np.float32),
        history_valid=np.ones(HISTORY, dtype=np.bool_),
        proposal_features=proposal_features,
        proposal_geometry=proposal_geometry,
        proposal_mask=np.ones(2, dtype=np.bool_),
        proprio_history=rng.normal(size=(HISTORY, 8)).astype(np.float32),
        previous_action=(
            np.zeros(7, dtype=np.float32) if previous_action is None else np.asarray(previous_action, dtype=np.float32)
        ),
        previous_action_valid=previous_action_valid,
        language=rng.normal(size=FEATURE_DIM).astype(np.float32),
    )


def _step(
    engine: OnlineObjectProgressEngine,
    *,
    episode: str,
    index: int,
    inputs: OnlineProgressInputs,
    reset: bool = False,
):
    return engine.step(episode_id=episode, reset=reset, request_index=index, inputs=inputs)


def test_two_episode_reset_and_carry_are_deterministic():
    model = _model()
    engine = _engine(model)
    first = _step(engine, episode="episode-a", index=0, reset=True, inputs=_inputs(1))
    carried = _step(
        engine,
        episode="episode-a",
        index=1,
        inputs=_inputs(2, previous_action=np.arange(7, dtype=np.float32), previous_action_valid=True),
    )
    assert not np.array_equal(first.progress_phase_probabilities, carried.progress_phase_probabilities)

    episode_b = _step(engine, episode="episode-b", index=0, inputs=_inputs(3))
    fresh = _step(_engine(model), episode="episode-b", index=0, inputs=_inputs(3))
    np.testing.assert_array_equal(episode_b.progress_phase_probabilities, fresh.progress_phase_probabilities)
    np.testing.assert_array_equal(episode_b.progress_visual_slots, fresh.progress_visual_slots)


def test_any_error_drops_tracker_and_belief_state():
    model = _model()
    engine = _engine(model)
    _step(engine, episode="episode", index=0, reset=True, inputs=_inputs(1))
    with pytest.raises(ValueError, match="Stale/out-of-order"):
        _step(
            engine,
            episode="episode",
            index=0,
            inputs=_inputs(2, previous_action=np.ones(7, dtype=np.float32), previous_action_valid=True),
        )
    assert engine.episode_id is None
    assert engine.next_request_index == 0
    restarted = _step(engine, episode="episode", index=0, reset=True, inputs=_inputs(3))
    fresh = _step(_engine(model), episode="episode", index=0, reset=True, inputs=_inputs(3))
    np.testing.assert_array_equal(restarted.progress_phase_probabilities, fresh.progress_phase_probabilities)


def test_previous_action_is_required_after_first_query_and_must_be_actual_shape():
    engine = _engine()
    _step(engine, episode="episode", index=0, reset=True, inputs=_inputs(1))
    with pytest.raises(ValueError, match="previous_action_valid must be true"):
        _step(engine, episode="episode", index=1, inputs=_inputs(2))
    assert engine.episode_id is None

    bad = _inputs(3, previous_action_valid=True)
    object.__setattr__(bad, "previous_action", np.zeros(6, dtype=np.float32))
    with pytest.raises(ValueError, match="previous_action must have shape"):
        _step(engine, episode="episode", index=0, reset=True, inputs=bad)


def test_offline_episode_and_online_steps_are_equivalent():
    model = _model()
    inputs = [
        _inputs(10),
        _inputs(11, previous_action=np.full(7, 0.2, dtype=np.float32), previous_action_valid=True),
        _inputs(12, previous_action=np.full(7, -0.3, dtype=np.float32), previous_action_valid=True),
    ]
    # Use fixed proposal identities so both paths receive the same causal
    # tracker sequence.
    for item in inputs[1:]:
        object.__setattr__(item, "proposal_features", inputs[0].proposal_features.copy())
        object.__setattr__(item, "proposal_geometry", inputs[0].proposal_geometry.copy())

    online_engine = _engine(model)
    online = [
        _step(online_engine, episode="episode", index=i, reset=i == 0, inputs=item) for i, item in enumerate(inputs)
    ]

    tracker = CausalSlotTracker(max_slots=MAX_SLOTS, max_age=8)
    tracked = [
        tracker.update(
            item.proposal_features.astype(np.float16).astype(np.float32),
            item.proposal_geometry.astype(np.float16).astype(np.float32),
            item.proposal_mask,
        )
        for item in inputs
    ]
    with torch.inference_mode():
        offline = model.forward_episode(
            visual_history=torch.from_numpy(np.stack([item.visual_history for item in inputs])),
            history_valid=torch.from_numpy(np.stack([item.history_valid for item in inputs])),
            tracked_slots=torch.from_numpy(np.stack([value.features for value in tracked])),
            geometry=torch.from_numpy(np.stack([value.geometry for value in tracked])),
            slot_mask=torch.from_numpy(np.stack([value.mask for value in tracked])),
            proprio_history=torch.from_numpy(np.stack([item.proprio_history for item in inputs])),
            previous_action=torch.from_numpy(np.stack([item.previous_action for item in inputs])),
            previous_action_valid=torch.from_numpy(
                np.asarray([item.previous_action_valid for item in inputs], dtype=np.bool_)
            ),
            language=torch.from_numpy(np.stack([item.language for item in inputs])),
            initial_belief=model.initial_belief(device="cpu"),
        )
    expected_phase = offline.phase_probabilities.numpy().astype(np.float16).astype(np.float32)
    expected_roles = offline.role_probabilities.numpy().astype(np.float16).astype(np.float32)
    # Batched GRU sequence and one-step GRU kernels can differ by one float16
    # ULP after the released serialization boundary.
    np.testing.assert_allclose(
        np.stack([value.progress_phase_probabilities for value in online]),
        expected_phase,
        atol=4e-5,
        rtol=0,
    )
    np.testing.assert_allclose(
        np.stack([value.progress_role_probabilities for value in online]),
        expected_roles,
        atol=4e-5,
        rtol=0,
    )


def test_future_mutation_cannot_change_prior_online_outputs():
    model = _model()
    prefix = [
        _inputs(20),
        _inputs(21, previous_action=np.ones(7, dtype=np.float32), previous_action_valid=True),
    ]
    left = _engine(model)
    right = _engine(model)
    left_prefix = [_step(left, episode="episode", index=i, reset=i == 0, inputs=item) for i, item in enumerate(prefix)]
    right_prefix = [
        _step(right, episode="episode", index=i, reset=i == 0, inputs=item) for i, item in enumerate(prefix)
    ]
    _step(
        left,
        episode="episode",
        index=2,
        inputs=_inputs(22, previous_action=np.ones(7, dtype=np.float32), previous_action_valid=True),
    )
    _step(
        right,
        episode="episode",
        index=2,
        inputs=_inputs(999, previous_action=np.ones(7, dtype=np.float32), previous_action_valid=True),
    )
    for left_value, right_value in zip(left_prefix, right_prefix, strict=True):
        np.testing.assert_array_equal(left_value.progress_phase_probabilities, right_value.progress_phase_probabilities)
