"""Episode-recurrent object-addressed progress belief for LIBERO+."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn
import torch.nn.functional

from openpi.training.progress_sidecar import PHASE_NAMES
from openpi.training.progress_sidecar import PRIMITIVE_NAMES
from openpi.training.progress_sidecar import ROLE_NAMES

HISTORY = 8
MAX_SLOTS = 16
NULL_SLOT = MAX_SLOTS
PROPRIO_DIM = 8
ACTION_DIM = 7


@dataclass(frozen=True)
class ProgressQueryConfig:
    feature_dim: int = 2048
    belief_dim: int = 256
    geometry_dim: int = 8
    history: int = HISTORY
    max_slots: int = MAX_SLOTS
    dropout: float = 0.1


@dataclass
class ProgressQueryOutput:
    belief: torch.Tensor
    final_belief: torch.Tensor
    phase_logits: torch.Tensor
    phase_probabilities: torch.Tensor
    primitive_logits: torch.Tensor
    skill_logits: torch.Tensor
    transition_logits: torch.Tensor
    completion_logits: torch.Tensor
    role_address_logits: torch.Tensor
    role_probabilities: torch.Tensor
    role_slot_probabilities: torch.Tensor


class ObjectProgressQuery(nn.Module):
    """Updates one causal progress belief over a complete episode query sequence."""

    def __init__(self, config: ProgressQueryConfig | None = None) -> None:
        super().__init__()
        config = ProgressQueryConfig() if config is None else config
        self.config = config
        width = config.belief_dim
        self.visual_norm = nn.LayerNorm(config.feature_dim)
        self.slot_norm = nn.LayerNorm(config.feature_dim)
        self.visual_projection = nn.Linear(config.feature_dim, width)
        self.slot_projection = nn.Linear(config.feature_dim, width)
        self.geometry_projection = nn.Sequential(nn.Linear(config.geometry_dim, width), nn.GELU())
        self.proprio_projection = nn.Sequential(nn.Linear(PROPRIO_DIM, width), nn.GELU())
        self.action_projection = nn.Sequential(nn.Linear(ACTION_DIM + 1, width), nn.GELU())
        self.language_projection = nn.Sequential(nn.LayerNorm(config.feature_dim), nn.Linear(config.feature_dim, width))
        self.history_embedding = nn.Parameter(torch.empty(config.history, width))
        self.temporal_fusion = nn.Sequential(nn.LayerNorm(width), nn.GELU())
        self.fusion = nn.Sequential(
            nn.Linear(5 * width, 2 * width),
            nn.LayerNorm(2 * width),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(2 * width, width),
            nn.LayerNorm(width),
        )
        self.recurrent = nn.GRU(width, width, batch_first=True)
        self.phase_head = nn.Linear(width, len(PHASE_NAMES))
        self.primitive_head = nn.Linear(width, len(PRIMITIVE_NAMES))
        self.skill_head = nn.Linear(width, 2)
        self.transition_head = nn.Linear(width, 1)
        self.completion_head = nn.Linear(width, 1)
        self.role_embedding = nn.Parameter(torch.empty(len(ROLE_NAMES), width))
        self.role_query = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
        self.null_address_head = nn.Linear(width, len(ROLE_NAMES))
        nn.init.normal_(self.role_embedding, std=0.02)
        nn.init.normal_(self.history_embedding, std=0.02)

    def initial_belief(
        self,
        *,
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
        batch_size: int = 1,
    ) -> torch.Tensor:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        return torch.zeros((batch_size, self.config.belief_dim), device=device, dtype=dtype)

    def _validate_inputs(
        self,
        *,
        visual_history: torch.Tensor,
        history_valid: torch.Tensor,
        tracked_slots: torch.Tensor,
        geometry: torch.Tensor,
        slot_mask: torch.Tensor,
        proprio_history: torch.Tensor,
        previous_action: torch.Tensor,
        previous_action_valid: torch.Tensor,
        language: torch.Tensor,
        initial_belief: torch.Tensor,
    ) -> int:
        row_count = visual_history.shape[0]
        expected = {
            "visual_history": (row_count, self.config.history, 2, self.config.feature_dim),
            "history_valid": (row_count, self.config.history),
            "tracked_slots": (row_count, self.config.max_slots, self.config.feature_dim),
            "geometry": (row_count, self.config.max_slots, self.config.geometry_dim),
            "slot_mask": (row_count, self.config.max_slots),
            "proprio_history": (row_count, self.config.history, PROPRIO_DIM),
            "previous_action": (row_count, ACTION_DIM),
            "previous_action_valid": (row_count,),
            "language": (row_count, self.config.feature_dim),
            "initial_belief": (row_count, self.config.belief_dim),
        }
        actual = {
            "visual_history": tuple(visual_history.shape),
            "history_valid": tuple(history_valid.shape),
            "tracked_slots": tuple(tracked_slots.shape),
            "geometry": tuple(geometry.shape),
            "slot_mask": tuple(slot_mask.shape),
            "proprio_history": tuple(proprio_history.shape),
            "previous_action": tuple(previous_action.shape),
            "previous_action_valid": tuple(previous_action_valid.shape),
            "language": tuple(language.shape),
            "initial_belief": tuple(initial_belief.shape),
        }
        if actual != expected:
            raise ValueError(f"ProgressQuery input contract mismatch: {actual} != {expected}")
        if not torch.all(history_valid.any(dim=1)):
            raise ValueError("Every progress query requires at least one causal history observation")
        if not torch.all(slot_mask.any(dim=1)):
            raise ValueError("Every progress query requires at least one tracked slot")
        return row_count

    def _encode_observation(
        self,
        *,
        visual_history: torch.Tensor,
        history_valid: torch.Tensor,
        tracked_slots: torch.Tensor,
        geometry: torch.Tensor,
        slot_mask: torch.Tensor,
        proprio_history: torch.Tensor,
        previous_action: torch.Tensor,
        previous_action_valid: torch.Tensor,
        language: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        history_weight = history_valid.to(visual_history.dtype)
        history_embedding = self.history_embedding[None, :, None]
        visual_tokens = self.temporal_fusion(
            self.visual_projection(self.visual_norm(visual_history)) + history_embedding
        )
        visual_summary = (visual_tokens * history_weight[:, :, None, None]).sum(dim=(1, 2))
        visual_summary = visual_summary / (2 * history_weight.sum(dim=1, keepdim=True))
        proprio_tokens = self.temporal_fusion(self.proprio_projection(proprio_history) + self.history_embedding[None])
        proprio_summary = (proprio_tokens * history_weight[:, :, None]).sum(dim=1)
        proprio_summary = proprio_summary / history_weight.sum(dim=1, keepdim=True)

        slot_tokens = self.slot_projection(self.slot_norm(tracked_slots)) + self.geometry_projection(geometry)
        slot_weight = slot_mask.to(slot_tokens.dtype)
        slot_tokens = slot_tokens * slot_weight[:, :, None]
        slot_summary = slot_tokens.sum(dim=1) / slot_weight.sum(dim=1, keepdim=True)
        action_summary = self.action_projection(
            torch.cat([previous_action, previous_action_valid.to(previous_action.dtype)[:, None]], dim=-1)
        )
        language_summary = self.language_projection(language)
        observation = self.fusion(
            torch.cat([visual_summary, proprio_summary, slot_summary, action_summary, language_summary], dim=-1)
        )
        return observation, slot_tokens

    def _decode_belief(
        self,
        belief: torch.Tensor,
        final_belief: torch.Tensor,
        slot_tokens: torch.Tensor,
        slot_mask: torch.Tensor,
    ) -> ProgressQueryOutput:
        role_query = self.role_query(belief[:, None] + self.role_embedding[None])
        address_logits = torch.einsum("qrd,qsd->qrs", role_query, slot_tokens) / math.sqrt(self.config.belief_dim)
        address_logits = address_logits.masked_fill(~slot_mask[:, None], torch.finfo(address_logits.dtype).min)
        null_logits = self.null_address_head(belief)[:, :, None]
        role_address_logits = torch.cat([address_logits, null_logits], dim=-1)
        role_probabilities = torch.softmax(role_address_logits.float(), dim=-1).to(role_address_logits.dtype)
        phase_logits = self.phase_head(belief)
        return ProgressQueryOutput(
            belief=belief,
            final_belief=final_belief,
            phase_logits=phase_logits,
            phase_probabilities=torch.softmax(phase_logits.float(), dim=-1).to(belief.dtype),
            primitive_logits=self.primitive_head(belief),
            skill_logits=self.skill_head(belief),
            transition_logits=self.transition_head(belief).squeeze(-1),
            completion_logits=self.completion_head(belief).squeeze(-1),
            role_address_logits=role_address_logits,
            role_probabilities=role_probabilities,
            role_slot_probabilities=role_probabilities[..., : self.config.max_slots],
        )

    def forward_episode(
        self,
        *,
        visual_history: torch.Tensor,
        history_valid: torch.Tensor,
        tracked_slots: torch.Tensor,
        geometry: torch.Tensor,
        slot_mask: torch.Tensor,
        proprio_history: torch.Tensor,
        previous_action: torch.Tensor,
        previous_action_valid: torch.Tensor,
        language: torch.Tensor,
        initial_belief: torch.Tensor,
    ) -> ProgressQueryOutput:
        query_count = visual_history.shape[0]
        if initial_belief.shape != (1, self.config.belief_dim):
            raise ValueError(
                f"Episode initial_belief must be [1,{self.config.belief_dim}], got {tuple(initial_belief.shape)}"
            )
        self._validate_inputs(
            visual_history=visual_history,
            history_valid=history_valid,
            tracked_slots=tracked_slots,
            geometry=geometry,
            slot_mask=slot_mask,
            proprio_history=proprio_history,
            previous_action=previous_action,
            previous_action_valid=previous_action_valid,
            language=language,
            initial_belief=initial_belief.expand(query_count, -1),
        )
        observation, slot_tokens = self._encode_observation(
            visual_history=visual_history,
            history_valid=history_valid,
            tracked_slots=tracked_slots,
            geometry=geometry,
            slot_mask=slot_mask,
            proprio_history=proprio_history,
            previous_action=previous_action,
            previous_action_valid=previous_action_valid,
            language=language,
        )

        belief, final = self.recurrent(observation[None], initial_belief[None])
        belief = belief[0]
        final_belief = final[0]
        return self._decode_belief(belief, final_belief, slot_tokens, slot_mask)

    def step(
        self,
        *,
        visual_history: torch.Tensor,
        history_valid: torch.Tensor,
        tracked_slots: torch.Tensor,
        geometry: torch.Tensor,
        slot_mask: torch.Tensor,
        proprio_history: torch.Tensor,
        previous_action: torch.Tensor,
        previous_action_valid: torch.Tensor,
        language: torch.Tensor,
        previous_belief: torch.Tensor,
    ) -> ProgressQueryOutput:
        """Advance independent episode beliefs by one causal policy query."""
        self._validate_inputs(
            visual_history=visual_history,
            history_valid=history_valid,
            tracked_slots=tracked_slots,
            geometry=geometry,
            slot_mask=slot_mask,
            proprio_history=proprio_history,
            previous_action=previous_action,
            previous_action_valid=previous_action_valid,
            language=language,
            initial_belief=previous_belief,
        )
        observation, slot_tokens = self._encode_observation(
            visual_history=visual_history,
            history_valid=history_valid,
            tracked_slots=tracked_slots,
            geometry=geometry,
            slot_mask=slot_mask,
            proprio_history=proprio_history,
            previous_action=previous_action,
            previous_action_valid=previous_action_valid,
            language=language,
        )
        belief, final = self.recurrent(observation[:, None], previous_belief[None])
        return self._decode_belief(belief[:, 0], final[0], slot_tokens, slot_mask)


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.to(values.dtype)
    return (values * weights).sum() / weights.sum().clamp_min(1)


def progress_query_loss(
    output: ProgressQueryOutput,
    target: dict[str, torch.Tensor],
    *,
    transition_pos_weight: float = 4.0,
) -> dict[str, torch.Tensor]:
    certain = ~target["uncertainty"]
    phase = _masked_mean(
        torch.nn.functional.cross_entropy(output.phase_logits, target["phase"], reduction="none"), certain
    )
    primitive = _masked_mean(
        torch.nn.functional.cross_entropy(output.primitive_logits, target["primitive"], reduction="none"), certain
    )
    skill = _masked_mean(
        torch.nn.functional.cross_entropy(output.skill_logits, target["skill"], reduction="none"), certain
    )
    transition_values = torch.nn.functional.binary_cross_entropy_with_logits(
        output.transition_logits,
        target["transition"].float(),
        pos_weight=output.transition_logits.new_tensor(transition_pos_weight),
        reduction="none",
    )
    transition = _masked_mean(transition_values, certain)
    completion_values = torch.nn.functional.binary_cross_entropy_with_logits(
        output.completion_logits, target["completion"].float(), reduction="none"
    )
    completion = _masked_mean(completion_values, certain)
    address_values = torch.nn.functional.cross_entropy(
        output.role_address_logits.flatten(0, 1), target["role_address"].flatten(), reduction="none"
    ).reshape_as(target["role_address"])
    address = _masked_mean(address_values, certain[:, None] & target["role_valid"])
    total = phase * 0.25 + primitive + skill * 0.5 + transition * 0.5 + completion * 0.25 + address
    return {
        "total": total,
        "phase": phase,
        "primitive": primitive,
        "skill": skill,
        "transition": transition,
        "completion": completion,
        "address": address,
    }
