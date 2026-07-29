"""Deterministic matched-noise wrapper for Stage 3E policy comparisons."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
from openpi_client import base_policy
from typing_extensions import override

NOISE_PROTOCOL = "stage3e_matched_noise_v1"
ACTION_HORIZON = 10
ACTION_DIM = 32


def matched_noise(rollout_key: str, *, action_horizon: int = ACTION_HORIZON) -> tuple[np.ndarray, str]:
    """Return deterministic noise for one rollout and the requested policy horizon."""

    if action_horizon <= 0:
        raise ValueError(f"action_horizon must be positive, got {action_horizon}")
    digest = hashlib.sha256(f"{NOISE_PROTOCOL}|{rollout_key}".encode()).digest()
    seed = int.from_bytes(digest[:8], "little")
    noise = np.random.default_rng(seed).standard_normal((action_horizon, ACTION_DIM), dtype=np.float32)
    return noise, hashlib.sha256(noise.tobytes()).hexdigest()


class Stage3eMatchedNoisePolicy(base_policy.BasePolicy):
    """Inject keyed noise and return the same proof fields as the baseline."""

    def __init__(self, policy: base_policy.BasePolicy, *, action_horizon: int = ACTION_HORIZON) -> None:
        self.policy = policy
        if action_horizon <= 0:
            raise ValueError(f"action_horizon must be positive, got {action_horizon}")
        self.action_horizon = action_horizon

    @property
    def metadata(self) -> dict[str, Any]:
        return {**self.policy.metadata, "matched_noise_action_horizon": self.action_horizon}

    @override
    def infer(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:
        data = dict(obs)
        rollout_key = data.pop("rollout_key", None)
        noise_sha256 = None
        if rollout_key is not None:
            if noise is not None:
                raise ValueError("Matched rollout noise cannot be overridden")
            noise, noise_sha256 = matched_noise(str(rollout_key), action_horizon=self.action_horizon)
        result = self.policy.infer(data, noise=noise)
        if rollout_key is not None:
            result["matched_rollout_key"] = str(rollout_key)
            result["matched_noise_sha256"] = noise_sha256
            result["matched_noise_protocol"] = NOISE_PROTOCOL
        return result

    @override
    def reset(self) -> None:
        self.policy.reset()
