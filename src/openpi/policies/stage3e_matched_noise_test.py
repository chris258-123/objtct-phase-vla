from __future__ import annotations

import numpy as np
import pytest

from openpi.policies import stage3e_matched_noise


class RecordingPolicy:
    def __init__(self) -> None:
        self.metadata = {"model": "candidate"}
        self.observation = None
        self.noise = None
        self.reset_count = 0

    def infer(self, obs, *, noise=None):
        self.observation = obs
        self.noise = noise
        return {"actions": np.zeros((5, 7), dtype=np.float32)}

    def reset(self) -> None:
        self.reset_count += 1


def test_keyed_noise_and_response_provenance_match_frozen_stage3e_contract() -> None:
    inner = RecordingPolicy()
    policy = stage3e_matched_noise.Stage3eMatchedNoisePolicy(inner)
    result = policy.infer({"prompt": "task", "rollout_key": "libero_goal/4/7/2"})

    expected_noise, expected_sha256 = stage3e_matched_noise.matched_noise("libero_goal/4/7/2")
    np.testing.assert_array_equal(inner.noise, expected_noise)
    assert inner.observation == {"prompt": "task"}
    assert result["matched_rollout_key"] == "libero_goal/4/7/2"
    assert result["matched_noise_sha256"] == expected_sha256
    assert result["matched_noise_protocol"] == "stage3e_matched_noise_v1"
    assert expected_sha256 == "6d721086ceaa69d964676c61ae62db11d1b1190152b36a7826b6d8b2da608cdb"


def test_matched_noise_cannot_be_overridden() -> None:
    policy = stage3e_matched_noise.Stage3eMatchedNoisePolicy(RecordingPolicy())
    with pytest.raises(ValueError, match="cannot be overridden"):
        policy.infer({"rollout_key": "key"}, noise=np.zeros((10, 32), dtype=np.float32))


def test_wrapper_delegates_metadata_reset_and_unkeyed_inference() -> None:
    inner = RecordingPolicy()
    policy = stage3e_matched_noise.Stage3eMatchedNoisePolicy(inner)
    supplied_noise = np.ones((10, 32), dtype=np.float32)
    result = policy.infer({"prompt": "task"}, noise=supplied_noise)
    policy.reset()
    assert policy.metadata == {"model": "candidate"}
    assert inner.noise is supplied_noise
    assert set(result) == {"actions"}
    assert inner.reset_count == 1
