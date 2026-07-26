"""Client-mode adapter for the frozen Stage 3E rollout protocol."""

from __future__ import annotations

from typing import Any

import numpy as np

from openpi_client import base_policy, object_progress_client

WEBSOCKET_CLIENT_MODE = "websocket_v1"
OBJECT_PROGRESS_CLIENT_MODE = object_progress_client.PROTOCOL_VERSION
OBJECT_PROGRESS_EXPLORATORY_CLIENT_MODE = "object_progress_exploratory_v2"
OBJECT_PROGRESS_CLIENT_MODES = (
    OBJECT_PROGRESS_CLIENT_MODE,
    OBJECT_PROGRESS_EXPLORATORY_CLIENT_MODE,
)
CLIENT_MODES = (WEBSOCKET_CLIENT_MODE, *OBJECT_PROGRESS_CLIENT_MODES)


class Stage3eClientPolicy(base_policy.BasePolicy):
    """Expose one rollout interface while keeping the baseline transport unchanged."""

    def __init__(self, policy: base_policy.BasePolicy, *, mode: str) -> None:
        if mode not in CLIENT_MODES:
            raise ValueError(f"Unsupported Stage 3E client mode: {mode!r}")
        self.mode = mode
        self.policy = (
            object_progress_client.ObjectProgressClientPolicy(policy)
            if mode in OBJECT_PROGRESS_CLIENT_MODES
            else policy
        )

    def start_episode(self, episode_id: str) -> None:
        if self.mode in OBJECT_PROGRESS_CLIENT_MODES:
            self.policy.start_episode(episode_id)

    def observe(self, *, base: np.ndarray, wrist: np.ndarray, state: np.ndarray) -> None:
        if self.mode in OBJECT_PROGRESS_CLIENT_MODES:
            self.policy.observe(base=base, wrist=wrist, state=state)

    def record_executed_action(self, action: np.ndarray) -> None:
        if self.mode in OBJECT_PROGRESS_CLIENT_MODES:
            self.policy.record_executed_action(action)

    def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
        if self.mode in OBJECT_PROGRESS_CLIENT_MODES and "por_history" in obs:
            raise ValueError("object_progress_online_v2 cannot send the legacy por_history field")
        return self.policy.infer(obs)

    def reset(self) -> None:
        self.policy.reset()
