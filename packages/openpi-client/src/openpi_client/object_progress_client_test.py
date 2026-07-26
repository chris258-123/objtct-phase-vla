from __future__ import annotations

import numpy as np
import pytest

from openpi_client.object_progress_client import ObjectProgressClientPolicy


class RecordingPolicy:
    def __init__(self):
        self.requests = []
        self.error = None
        self.returned_state = "echo"

    def infer(self, obs):
        self.requests.append(obs)
        if self.error is not None:
            raise self.error
        request = obs["object_progress"]
        returned_state = (
            {"episode_id": request["episode_id"], "request_index": request["request_index"]}
            if self.returned_state == "echo"
            else self.returned_state
        )
        return {
            "actions": np.zeros((2, 7), dtype=np.float32),
            "object_progress_state": returned_state,
        }

    def reset(self):
        pass


def _observe(policy: ObjectProgressClientPolicy, value: int = 0):
    policy.observe(
        base=np.full((256, 256, 3), value, dtype=np.uint8),
        wrist=np.full((256, 256, 3), value + 1, dtype=np.uint8),
        state=np.full(8, value, dtype=np.float32),
    )


def _observation():
    return {
        "observation/image": np.zeros((224, 224, 3), dtype=np.uint8),
        "observation/wrist_image": np.zeros((224, 224, 3), dtype=np.uint8),
        "observation/state": np.zeros(8, dtype=np.float32),
        "prompt": "task",
    }


def test_only_recorded_executed_action_is_sent_on_next_replan():
    transport = RecordingPolicy()
    policy = ObjectProgressClientPolicy(transport)
    policy.start_episode("episode")
    _observe(policy)
    policy.infer(_observation())
    first = transport.requests[-1]["object_progress"]
    assert first["reset"] is True
    assert first["request_index"] == 0
    assert first["previous_action_valid"] is False
    np.testing.assert_array_equal(first["previous_action"], np.zeros(7, dtype=np.float32))

    with pytest.raises(RuntimeError, match="actually executed"):
        policy.infer(_observation())
    executed = np.arange(7, dtype=np.float32)
    policy.record_executed_action(executed)
    _observe(policy, 2)
    policy.infer(_observation())
    second = transport.requests[-1]["object_progress"]
    assert second["reset"] is False
    assert second["request_index"] == 1
    assert second["previous_action_valid"] is True
    np.testing.assert_array_equal(second["previous_action"], executed)


def test_error_forces_explicit_reset_and_clears_previous_action():
    transport = RecordingPolicy()
    policy = ObjectProgressClientPolicy(transport)
    policy.start_episode("episode")
    _observe(policy)
    transport.error = RuntimeError("server error")
    with pytest.raises(RuntimeError, match="server error"):
        policy.infer(_observation())
    transport.error = None
    policy.infer(_observation())
    request = transport.requests[-1]["object_progress"]
    assert request["reset"] is True
    assert request["request_index"] == 0
    assert request["previous_action_valid"] is False
    np.testing.assert_array_equal(request["previous_action"], np.zeros(7, dtype=np.float32))


def test_history_is_left_padded_with_an_explicit_validity_mask():
    transport = RecordingPolicy()
    policy = ObjectProgressClientPolicy(transport)
    policy.start_episode("episode")
    _observe(policy, 3)
    policy.infer(_observation())
    history = transport.requests[-1]["object_progress"]["history"]
    np.testing.assert_array_equal(history["valid"], [False] * 7 + [True])
    assert np.all(history["base"][:-1] == 0)
    assert np.all(history["base"][-1] == 3)


@pytest.mark.parametrize(
    "returned_state",
    [
        {"episode_id": "other", "request_index": 0},
        {"episode_id": "episode", "request_index": 1},
        None,
    ],
)
def test_response_must_echo_episode_and_request_identity(returned_state):
    transport = RecordingPolicy()
    transport.returned_state = returned_state if returned_state is not None else {}
    policy = ObjectProgressClientPolicy(transport)
    policy.start_episode("episode")
    _observe(policy)

    with pytest.raises(ValueError, match="episode/request state"):
        policy.infer(_observation())


def test_five_frame_updates_have_one_decoder_request():
    transport = RecordingPolicy()
    policy = ObjectProgressClientPolicy(transport)
    policy.start_episode("episode")
    for frame in range(5):
        _observe(policy, frame)
        observation = _observation()
        observation["decode_action"] = frame == 0
        policy.infer(observation)
        if frame < 4:
            policy.record_executed_action(np.full(7, frame, dtype=np.float32))

    requests = [request["object_progress"] for request in transport.requests]
    assert [request["request_index"] for request in requests] == [0, 1, 2, 3, 4]
    assert [request["decode_action"] for request in requests] == [True, False, False, False, False]
