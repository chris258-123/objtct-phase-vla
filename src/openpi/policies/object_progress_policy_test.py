from __future__ import annotations

from typing import ClassVar

import numpy as np
import pytest

from openpi.policies.object_progress_online import PROTOCOL_VERSION
from openpi.policies.object_progress_online import SOURCE_ORIENTATION
from openpi.policies.object_progress_online import ObjectProgressOnlinePolicy


class FakePolicy:
    metadata: ClassVar = {"name": "fake"}

    def __init__(self):
        self.observation = None
        self.reset_count = 0

    def infer(self, obs, *, noise=None):
        self.observation = obs
        return {"actions": np.zeros((2, 7), dtype=np.float32)}

    def reset(self):
        self.reset_count += 1


class FakeEncoder:
    def __init__(self):
        self.base = None
        self.wrist = None

    def __call__(self, base, wrist):
        self.base = base
        self.wrist = wrist
        return (
            np.zeros((8, 2, 2048), dtype=np.float32),
            np.zeros((256, 2048), dtype=np.float32),
        )


class FakeWorker:
    def __init__(self, error: Exception | None = None):
        self.error = error
        self.request = None
        self.arrays = None
        self.reset_count = 0

    def step(self, request, arrays):
        self.request = request
        self.arrays = arrays
        if self.error is not None:
            raise self.error
        roles = np.zeros((3, 17), dtype=np.float32)
        roles[:, -1] = 1
        return {
            "progress_phase_probabilities": np.full(4, 0.25, dtype=np.float32),
            "progress_role_probabilities": roles,
            "progress_visual_slots": np.zeros((16, 2048), dtype=np.float32),
            "progress_geometry": np.zeros((16, 8), dtype=np.float32),
            "progress_slot_mask": np.ones(16, dtype=np.bool_),
        }

    def reset(self):
        self.reset_count += 1

    def close(self):
        pass


def _observation():
    base = np.zeros((8, 256, 256, 3), dtype=np.uint8)
    wrist = np.zeros_like(base)
    base[:, :, :128] = 10
    base[:, :, 128:] = 200
    wrist[:, :, :128] = 20
    wrist[:, :, 128:] = 220
    current_base = np.zeros((224, 224, 3), dtype=np.uint8)
    current_wrist = np.zeros_like(current_base)
    current_base[:, :112] = 30
    current_base[:, 112:] = 230
    current_wrist[:, :112] = 40
    current_wrist[:, 112:] = 240
    return {
        "observation/image": current_base,
        "observation/wrist_image": current_wrist,
        "observation/state": np.zeros(8, dtype=np.float32),
        "prompt": "Pick Object",
        "object_progress": {
            "version": PROTOCOL_VERSION,
            "episode_id": "episode",
            "reset": True,
            "request_index": 0,
            "decode_action": True,
            "previous_action": np.zeros(7, dtype=np.float32),
            "previous_action_valid": False,
            "camera_order": ["base", "wrist"],
            "source_orientation": SOURCE_ORIENTATION,
            "history": {
                "base": base,
                "wrist": wrist,
                "state": np.zeros((8, 8), dtype=np.float32),
                "valid": np.ones(8, dtype=np.bool_),
            },
        },
    }


def test_camera_order_and_horizontal_flip_match_training_contract():
    base_policy = FakePolicy()
    encoder = FakeEncoder()
    worker = FakeWorker()
    policy = ObjectProgressOnlinePolicy(
        base_policy,
        encoder=encoder,
        worker=worker,
        task_map={"pick object": 7},
    )
    original = _observation()
    original["object_progress"]["history"]["base"][0, 3, 7] = np.asarray([1, 2, 3], dtype=np.uint8)
    original["observation/image"][5, 7] = np.asarray([4, 5, 6], dtype=np.uint8)
    result = policy.infer(original)

    np.testing.assert_array_equal(encoder.base, np.flip(original["object_progress"]["history"]["base"], axis=2))
    np.testing.assert_array_equal(encoder.wrist, np.flip(original["object_progress"]["history"]["wrist"], axis=2))
    # [T,H,W,C] flips width (axis 2), never the RGB channel order.
    np.testing.assert_array_equal(encoder.base[0, 3, 256 - 1 - 7], [1, 2, 3])
    np.testing.assert_array_equal(encoder.base[0, 3, 7], [200, 200, 200])
    np.testing.assert_array_equal(
        base_policy.observation["observation/image"],
        np.flip(original["observation/image"], axis=1),
    )
    # [H,W,C] flips width (axis 1), also preserving channels.
    np.testing.assert_array_equal(base_policy.observation["observation/image"][5, 224 - 1 - 7], [4, 5, 6])
    np.testing.assert_array_equal(worker.arrays["current_base"], encoder.base[-1])
    np.testing.assert_array_equal(
        base_policy.observation["progress_phase_probabilities"],
        np.full(4, 0.25, dtype=np.float32),
    )
    assert "progress_belief" not in base_policy.observation
    assert worker.arrays["task_index"] == 7
    assert result["object_progress_state"] == {"episode_id": "episode", "request_index": 0}
    assert result["object_progress_summary"] == {
        "phase": {"argmax": 0, "label": "approach", "confidence": 0.25},
        "role": {
            "assignments": [
                {"role": "primary", "slot": None, "confidence": 1.0},
                {"role": "goal", "slot": None, "confidence": 1.0},
                {"role": "fixture", "slot": None, "confidence": 1.0},
            ]
        },
        "slots": {"active_count": 16, "active_indices": list(range(16))},
    }


def test_canonical_action_orientation_keeps_action_images_unflipped():
    base_policy = FakePolicy()
    encoder = FakeEncoder()
    policy = ObjectProgressOnlinePolicy(
        base_policy,
        encoder=encoder,
        worker=FakeWorker(),
        task_map={"pick object": 7},
        action_input_orientation="canonical_unflipped",
    )
    original = _observation()

    policy.infer(original)

    np.testing.assert_array_equal(encoder.base, np.flip(original["object_progress"]["history"]["base"], axis=2))
    np.testing.assert_array_equal(base_policy.observation["observation/image"], original["observation/image"])
    np.testing.assert_array_equal(
        base_policy.observation["observation/wrist_image"],
        original["observation/wrist_image"],
    )
    assert policy.metadata["object_progress_protocol"]["action_input_orientation"] == "canonical_unflipped"


def test_camera_contract_fails_closed_and_resets_worker():
    worker = FakeWorker()
    policy = ObjectProgressOnlinePolicy(
        FakePolicy(),
        encoder=FakeEncoder(),
        worker=worker,
        task_map={"pick object": 7},
    )
    observation = _observation()
    observation["object_progress"]["camera_order"] = ["wrist", "base"]
    with pytest.raises(ValueError, match="camera_order"):
        policy.infer(observation)
    assert worker.reset_count == 1


def test_v1_protocol_is_rejected_and_resets_worker():
    worker = FakeWorker()
    policy = ObjectProgressOnlinePolicy(
        FakePolicy(),
        encoder=FakeEncoder(),
        worker=worker,
        task_map={"pick object": 7},
    )
    observation = _observation()
    observation["object_progress"]["version"] = "object_progress_online_v1"
    with pytest.raises(ValueError, match="Unsupported"):
        policy.infer(observation)
    assert worker.reset_count == 1
    assert worker.request is None


def test_inference_error_resets_online_worker_state():
    worker = FakeWorker(RuntimeError("inference failed"))
    policy = ObjectProgressOnlinePolicy(
        FakePolicy(),
        encoder=FakeEncoder(),
        worker=worker,
        task_map={"pick object": 7},
    )
    with pytest.raises(RuntimeError, match="inference failed"):
        policy.infer(_observation())
    assert worker.reset_count == 1


def test_advance_runs_worker_without_decoding_actions():
    base_policy = FakePolicy()
    worker = FakeWorker()
    policy = ObjectProgressOnlinePolicy(
        base_policy,
        encoder=FakeEncoder(),
        worker=worker,
        task_map={"pick object": 7},
    )
    observation = _observation()
    observation["object_progress"]["decode_action"] = False
    result = policy.infer(observation)

    assert worker.request["decode_action"] is False
    assert base_policy.observation is None
    assert set(result) == {"object_progress_state", "object_progress_summary"}
    assert result["object_progress_state"] == {"episode_id": "episode", "request_index": 0}
