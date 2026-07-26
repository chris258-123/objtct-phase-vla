"""Strict client-side state for ObjectProgress online inference."""

from __future__ import annotations

import collections
from typing import Any

import numpy as np

from openpi_client import base_policy

PROTOCOL_VERSION = "object_progress_online_v2"
CAMERA_ORDER = ("base", "wrist")
SOURCE_ORIENTATION = "libero_canonical_unflipped"
HISTORY = 8


class ObjectProgressClientPolicy(base_policy.BasePolicy):
    """Sends episode state and only actions confirmed as executed by the caller."""

    def __init__(self, policy: base_policy.BasePolicy) -> None:
        self.policy = policy
        self._base: collections.deque[np.ndarray] = collections.deque(maxlen=HISTORY)
        self._wrist: collections.deque[np.ndarray] = collections.deque(maxlen=HISTORY)
        self._state: collections.deque[np.ndarray] = collections.deque(maxlen=HISTORY)
        self._episode_id: str | None = None
        self._request_index = 0
        self._must_reset = True
        self._previous_action = np.zeros(7, dtype=np.float32)
        self._previous_action_valid = False
        self._executed_since_query = False

    def start_episode(self, episode_id: str) -> None:
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise ValueError("episode_id must be a non-empty string")
        self._base.clear()
        self._wrist.clear()
        self._state.clear()
        self._episode_id = episode_id
        self._request_index = 0
        self._must_reset = True
        self._previous_action.fill(0)
        self._previous_action_valid = False
        self._executed_since_query = False

    def observe(self, *, base: np.ndarray, wrist: np.ndarray, state: np.ndarray) -> None:
        base = np.asarray(base)
        wrist = np.asarray(wrist)
        state = np.asarray(state)
        if base.shape != (256, 256, 3) or base.dtype != np.uint8:
            raise ValueError(f"base must be (256,256,3)/uint8, got {base.shape}/{base.dtype}")
        if wrist.shape != (256, 256, 3) or wrist.dtype != np.uint8:
            raise ValueError(f"wrist must be (256,256,3)/uint8, got {wrist.shape}/{wrist.dtype}")
        if state.shape != (8,) or state.dtype != np.float32 or not np.all(np.isfinite(state)):
            raise ValueError("state must be a finite float32 vector with shape (8,)")
        self._base.append(base.copy())
        self._wrist.append(wrist.copy())
        self._state.append(state.copy())

    def record_executed_action(self, action: np.ndarray) -> None:
        """Record an action only after the environment accepted/executed it."""
        action = np.asarray(action)
        if action.shape != (7,) or action.dtype != np.float32 or not np.all(np.isfinite(action)):
            raise ValueError("executed action must be a finite float32 vector with shape (7,)")
        if self._episode_id is None:
            raise RuntimeError("start_episode must be called before recording actions")
        self._previous_action = action.copy()
        self._previous_action_valid = True
        self._executed_since_query = True

    @staticmethod
    def _pad(values: collections.deque[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        if not values:
            raise RuntimeError("At least one observation is required before inference")
        valid = np.zeros(HISTORY, dtype=np.bool_)
        valid[-len(values) :] = True
        output = np.zeros((HISTORY, *values[0].shape), dtype=values[0].dtype)
        output[-len(values) :] = np.stack(tuple(values), axis=0)
        return output, valid

    def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
        if self._episode_id is None:
            raise RuntimeError("start_episode must be called before inference")
        if self._request_index > 0 and not self._executed_since_query:
            raise RuntimeError("A new policy query requires an actually executed action since the previous query")
        data = dict(obs)
        decode_action = data.pop("decode_action", True)
        if type(decode_action) is not bool:
            raise ValueError("decode_action must be a bool")
        base, valid = self._pad(self._base)
        wrist, wrist_valid = self._pad(self._wrist)
        state, state_valid = self._pad(self._state)
        if not np.array_equal(valid, wrist_valid) or not np.array_equal(valid, state_valid):
            raise RuntimeError("Camera and state history lengths diverged")
        data["object_progress"] = {
            "version": PROTOCOL_VERSION,
            "episode_id": self._episode_id,
            "reset": self._must_reset,
            "request_index": self._request_index,
            "decode_action": decode_action,
            "previous_action": self._previous_action.copy(),
            "previous_action_valid": self._previous_action_valid,
            "camera_order": list(CAMERA_ORDER),
            "source_orientation": SOURCE_ORIENTATION,
            "history": {
                "base": base,
                "wrist": wrist,
                "state": state,
                "valid": valid,
            },
        }
        try:
            result = self.policy.infer(data)
        except Exception:
            # The server invalidates tracker and GRU state on every error. Make
            # the next request an explicit fresh segment as well.
            self._request_index = 0
            self._must_reset = True
            self._previous_action.fill(0)
            self._previous_action_valid = False
            self._executed_since_query = False
            raise
        expected_state = {"episode_id": self._episode_id, "request_index": self._request_index}
        if result.get("object_progress_state") != expected_state:
            self._request_index = 0
            self._must_reset = True
            self._previous_action.fill(0)
            self._previous_action_valid = False
            self._executed_since_query = False
            raise ValueError("Server returned a different object-progress episode/request state")
        self._request_index += 1
        self._must_reset = False
        self._executed_since_query = False
        return result

    def reset(self) -> None:
        self.policy.reset()
        self._base.clear()
        self._wrist.clear()
        self._state.clear()
        self._episode_id = None
        self._request_index = 0
        self._must_reset = True
        self._previous_action.fill(0)
        self._previous_action_valid = False
        self._executed_since_query = False
