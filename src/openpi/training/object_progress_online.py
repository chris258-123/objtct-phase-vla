"""Causal online state for the unified ObjectProgress policy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from openpi.training.causal_slot_tracker import CausalSlotTracker
from openpi.training.progress_query import ACTION_DIM
from openpi.training.progress_query import ObjectProgressQuery
from openpi.training.progress_query import ProgressQueryOutput

CAMERA_ORDER = ("base", "wrist")
HISTORY = 8
MAX_SLOTS = 16
MAX_AGE = 8
FEATURE_DIM = 2048
GEOMETRY_DIM = 8
PROPRIO_DIM = 8
TRAINING_ORIENTATION = "training_horizontal_flip"


def _array(
    value: Any,
    *,
    name: str,
    shape: tuple[int, ...],
    dtype: np.dtype,
    finite: bool = True,
) -> np.ndarray:
    array = np.asarray(value)
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
    if array.dtype != dtype:
        raise ValueError(f"{name} must have dtype {dtype.name}, got {array.dtype}")
    if finite and not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


def _bool(value: Any, *, name: str) -> bool:
    if not isinstance(value, bool | np.bool_):
        raise ValueError(f"{name} must be boolean")
    return bool(value)


def _request_index(value: Any) -> int:
    if not isinstance(value, int | np.integer) or isinstance(value, bool | np.bool_) or int(value) < 0:
        raise ValueError("request_index must be a non-negative integer")
    return int(value)


def _episode_id(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("episode_id must be a non-empty string")
    return value


@dataclass(frozen=True)
class ProgressNormalization:
    proprio_mean: np.ndarray
    proprio_std: np.ndarray
    action_mean: np.ndarray
    action_std: np.ndarray
    geometry_mean: np.ndarray
    geometry_std: np.ndarray

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> ProgressNormalization:
        expected = {
            "proprio_mean": (PROPRIO_DIM,),
            "proprio_std": (PROPRIO_DIM,),
            "action_mean": (ACTION_DIM,),
            "action_std": (ACTION_DIM,),
            "geometry_mean": (GEOMETRY_DIM,),
            "geometry_std": (GEOMETRY_DIM,),
        }
        if set(payload) != set(expected):
            raise ValueError(f"Normalization fields differ from the online contract: {set(payload)}")
        values = {
            name: _array(
                np.asarray(payload[name], dtype=np.float32),
                name=f"normalization.{name}",
                shape=shape,
                dtype=np.dtype(np.float32),
            )
            for name, shape in expected.items()
        }
        for name in ("proprio_std", "action_std", "geometry_std"):
            if np.any(values[name] <= 0):
                raise ValueError(f"normalization.{name} must be positive")
        return cls(**values)


@dataclass(frozen=True)
class OnlineProgressInputs:
    visual_history: np.ndarray
    history_valid: np.ndarray
    proposal_features: np.ndarray
    proposal_geometry: np.ndarray
    proposal_mask: np.ndarray
    proprio_history: np.ndarray
    previous_action: np.ndarray
    previous_action_valid: bool
    language: np.ndarray


@dataclass(frozen=True)
class OnlineProgressResult:
    progress_phase_probabilities: np.ndarray
    progress_role_probabilities: np.ndarray
    progress_visual_slots: np.ndarray
    progress_geometry: np.ndarray
    progress_slot_mask: np.ndarray


class OnlineObjectProgressEngine:
    """Owns exactly one episode-local tracker and recurrent belief."""

    def __init__(
        self,
        model: ObjectProgressQuery,
        normalization: ProgressNormalization,
        *,
        device: torch.device | str,
    ) -> None:
        config = model.config
        if (
            config.history != HISTORY
            or config.max_slots != MAX_SLOTS
            or config.feature_dim != FEATURE_DIM
            or config.geometry_dim != GEOMETRY_DIM
            or config.belief_dim != 256
        ):
            raise ValueError(f"Progress checkpoint config is incompatible with the unified runtime: {config}")
        self.model = model.to(device).eval()
        self.normalization = normalization
        self.device = torch.device(device)
        self.tracker = CausalSlotTracker(max_slots=MAX_SLOTS, max_age=MAX_AGE)
        self._episode_id: str | None = None
        self._next_request_index = 0
        self._belief: torch.Tensor | None = None

    @property
    def episode_id(self) -> str | None:
        return self._episode_id

    @property
    def next_request_index(self) -> int:
        return self._next_request_index

    def reset(self) -> None:
        self.tracker.reset()
        self._episode_id = None
        self._next_request_index = 0
        self._belief = None

    def _start_episode(self, episode_id: str) -> None:
        self.tracker.reset()
        self._episode_id = episode_id
        self._next_request_index = 0
        self._belief = self.model.initial_belief(device=self.device)

    def _validate_protocol(
        self,
        *,
        episode_id: Any,
        reset: Any,
        request_index: Any,
        previous_action: Any,
        previous_action_valid: Any,
    ) -> tuple[str, bool, int, np.ndarray, bool]:
        episode = _episode_id(episode_id)
        should_reset = _bool(reset, name="reset")
        index = _request_index(request_index)
        action = _array(
            previous_action,
            name="previous_action",
            shape=(ACTION_DIM,),
            dtype=np.dtype(np.float32),
        )
        action_valid = _bool(previous_action_valid, name="previous_action_valid")
        starts_episode = self._episode_id is None or episode != self._episode_id or should_reset
        expected_index = 0 if starts_episode else self._next_request_index
        if index != expected_index:
            raise ValueError(f"Stale/out-of-order request_index {index}; expected {expected_index}")
        if starts_episode:
            if action_valid or np.any(action != 0):
                raise ValueError("Episode-start previous_action must be invalid and exactly zero")
        elif not action_valid:
            raise ValueError("previous_action_valid must be true after the first policy query")
        return episode, should_reset, index, action, action_valid

    def _validate_inputs(
        self,
        inputs: OnlineProgressInputs,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        visual_history = _array(
            inputs.visual_history,
            name="visual_history",
            shape=(HISTORY, len(CAMERA_ORDER), FEATURE_DIM),
            dtype=np.dtype(np.float32),
        )
        history_valid = _array(
            inputs.history_valid,
            name="history_valid",
            shape=(HISTORY,),
            dtype=np.dtype(np.bool_),
            finite=False,
        )
        if not np.any(history_valid):
            raise ValueError("history_valid must contain at least one causal frame")
        proposal_features = np.asarray(inputs.proposal_features)
        proposal_geometry = np.asarray(inputs.proposal_geometry)
        proposal_mask = np.asarray(inputs.proposal_mask)
        proposal_count = proposal_features.shape[0] if proposal_features.ndim == 2 else -1
        if not 0 <= proposal_count <= MAX_SLOTS:
            raise ValueError(f"proposal_features must have [0,{MAX_SLOTS}] rows")
        proposal_features = _array(
            proposal_features,
            name="proposal_features",
            shape=(proposal_count, FEATURE_DIM),
            dtype=np.dtype(np.float32),
        )
        proposal_geometry = _array(
            proposal_geometry,
            name="proposal_geometry",
            shape=(proposal_count, GEOMETRY_DIM),
            dtype=np.dtype(np.float32),
        )
        proposal_mask = _array(
            proposal_mask,
            name="proposal_mask",
            shape=(proposal_count,),
            dtype=np.dtype(np.bool_),
            finite=False,
        )
        if not np.any(proposal_mask):
            raise ValueError("The learned proposal detector returned no valid proposal")
        proprio_history = _array(
            inputs.proprio_history,
            name="proprio_history",
            shape=(HISTORY, PROPRIO_DIM),
            dtype=np.dtype(np.float32),
        )
        language = _array(
            inputs.language,
            name="language",
            shape=(FEATURE_DIM,),
            dtype=np.dtype(np.float32),
        )
        return (
            visual_history,
            history_valid,
            proposal_features,
            proposal_geometry,
            proposal_mask,
            proprio_history,
            language,
        )

    def step(
        self,
        *,
        episode_id: Any,
        reset: Any,
        request_index: Any,
        inputs: OnlineProgressInputs,
    ) -> OnlineProgressResult:
        """Advance one replan; every exception invalidates all episode state."""
        try:
            episode, should_reset, index, previous_action, previous_action_valid = self._validate_protocol(
                episode_id=episode_id,
                reset=reset,
                request_index=request_index,
                previous_action=inputs.previous_action,
                previous_action_valid=inputs.previous_action_valid,
            )
            (
                visual_history,
                history_valid,
                proposal_features,
                proposal_geometry,
                proposal_mask,
                proprio_history,
                language,
            ) = self._validate_inputs(inputs)
            if self._episode_id is None or episode != self._episode_id or should_reset:
                self._start_episode(episode)
            assert self._belief is not None

            # Match the released sidecar serialization boundary before tracking.
            proposal_features = proposal_features.astype(np.float16).astype(np.float32)
            proposal_geometry = proposal_geometry.astype(np.float16).astype(np.float32)
            tracked = self.tracker.update(proposal_features, proposal_geometry, proposal_mask)
            normalized_geometry = (
                tracked.geometry - self.normalization.geometry_mean
            ) / self.normalization.geometry_std
            normalized_geometry[~tracked.mask] = 0
            normalized_proprio = (proprio_history - self.normalization.proprio_mean) / self.normalization.proprio_std
            normalized_action = (previous_action - self.normalization.action_mean) / self.normalization.action_std
            if not previous_action_valid:
                normalized_action.fill(0)

            def tensor(value: np.ndarray) -> torch.Tensor:
                return torch.from_numpy(value).to(self.device)[None]

            with torch.inference_mode():
                output: ProgressQueryOutput = self.model.step(
                    visual_history=tensor(visual_history),
                    history_valid=tensor(history_valid),
                    tracked_slots=tensor(tracked.features),
                    geometry=tensor(normalized_geometry.astype(np.float32)),
                    slot_mask=tensor(tracked.mask),
                    proprio_history=tensor(normalized_proprio.astype(np.float32)),
                    previous_action=tensor(normalized_action.astype(np.float32)),
                    previous_action_valid=tensor(np.asarray(previous_action_valid, dtype=np.bool_)),
                    language=tensor(language),
                    previous_belief=self._belief,
                )
            self._belief = output.final_belief.detach()
            self._next_request_index = index + 1

            def released(value: torch.Tensor | np.ndarray) -> np.ndarray:
                if isinstance(value, torch.Tensor):
                    value = value[0].detach().float().cpu().numpy()
                return np.asarray(value).astype(np.float16).astype(np.float32)

            return OnlineProgressResult(
                progress_phase_probabilities=released(output.phase_probabilities),
                progress_role_probabilities=released(output.role_probabilities),
                progress_visual_slots=released(tracked.features),
                progress_geometry=released(normalized_geometry),
                progress_slot_mask=tracked.mask.copy(),
            )
        except Exception:
            self.reset()
            raise
