from __future__ import annotations

import numpy as np
import pytest

from openpi_client import object_progress_client, stage3e_client


class RecordingPolicy:
    def __init__(self) -> None:
        self.requests = []

    def infer(self, obs):
        self.requests.append(obs)
        result = {"actions": np.zeros((5, 7), dtype=np.float32)}
        if "object_progress" in obs:
            protocol = obs["object_progress"]
            result["object_progress_state"] = {
                "episode_id": protocol["episode_id"],
                "request_index": protocol["request_index"],
            }
        return result

    def reset(self) -> None:
        pass


def _observation() -> dict:
    return {
        "observation/image": np.zeros((256, 256, 3), dtype=np.uint8),
        "observation/wrist_image": np.zeros((256, 256, 3), dtype=np.uint8),
        "observation/state": np.zeros(8, dtype=np.float32),
        "prompt": "task",
        "rollout_key": "libero_object/2/3/0",
    }


def _observe(policy: stage3e_client.Stage3eClientPolicy, value: int) -> None:
    policy.observe(
        base=np.full((256, 256, 3), value, dtype=np.uint8),
        wrist=np.full((256, 256, 3), value + 1, dtype=np.uint8),
        state=np.full(8, value, dtype=np.float32),
    )


@pytest.mark.parametrize("mode", stage3e_client.OBJECT_PROGRESS_CLIENT_MODES)
def test_object_progress_mode_sends_exact_v2_contract_and_executed_action(mode: str) -> None:
    transport = RecordingPolicy()
    policy = stage3e_client.Stage3eClientPolicy(
        transport,
        mode=mode,
    )
    policy.start_episode("libero_object/2/3")
    _observe(policy, 1)
    policy.infer(_observation())

    first = transport.requests[-1]
    assert first["rollout_key"] == "libero_object/2/3/0"
    assert "por_history" not in first
    protocol = first["object_progress"]
    assert set(protocol) == {
        "version",
        "episode_id",
        "reset",
        "request_index",
        "previous_action",
        "previous_action_valid",
        "camera_order",
        "source_orientation",
        "history",
    }
    assert protocol["version"] == object_progress_client.PROTOCOL_VERSION
    assert protocol["reset"] is True
    assert protocol["request_index"] == 0
    assert protocol["previous_action_valid"] is False
    np.testing.assert_array_equal(protocol["history"]["valid"], [False] * 7 + [True])

    executed = np.arange(7, dtype=np.float32)
    policy.record_executed_action(executed)
    _observe(policy, 2)
    policy.infer(_observation())
    protocol = transport.requests[-1]["object_progress"]
    assert protocol["reset"] is False
    assert protocol["request_index"] == 1
    assert protocol["previous_action_valid"] is True
    np.testing.assert_array_equal(protocol["previous_action"], executed)
    np.testing.assert_array_equal(protocol["history"]["valid"], [False] * 6 + [True, True])


def test_websocket_mode_preserves_the_baseline_request() -> None:
    transport = RecordingPolicy()
    policy = stage3e_client.Stage3eClientPolicy(transport, mode=stage3e_client.WEBSOCKET_CLIENT_MODE)
    policy.start_episode("episode")
    _observe(policy, 1)
    policy.record_executed_action(np.arange(7, dtype=np.float32))
    observation = _observation()
    policy.infer(observation)
    assert transport.requests == [observation]
    assert "object_progress" not in transport.requests[0]


def test_unknown_client_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported Stage 3E client mode"):
        stage3e_client.Stage3eClientPolicy(RecordingPolicy(), mode="implicit")


def test_object_progress_mode_rejects_legacy_history() -> None:
    policy = stage3e_client.Stage3eClientPolicy(
        RecordingPolicy(),
        mode=stage3e_client.OBJECT_PROGRESS_CLIENT_MODE,
    )
    policy.start_episode("episode")
    _observe(policy, 1)
    with pytest.raises(ValueError, match="legacy por_history"):
        policy.infer(_observation() | {"por_history": {}})
