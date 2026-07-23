import dataclasses
from typing import TYPE_CHECKING, Literal

import flax.nnx as nnx
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import model as _model
import openpi.models.gemma as _gemma
from openpi.shared import array_typing as at
import openpi.shared.nnx_utils as nnx_utils

if TYPE_CHECKING:
    from openpi.models.pi0 import Pi0


@dataclasses.dataclass(frozen=True)
class Pi0Config(_model.BaseModelConfig):
    dtype: str = "bfloat16"
    paligemma_variant: _gemma.Variant = "gemma_2b"
    action_expert_variant: _gemma.Variant = "gemma_300m"

    # Set the model specific defaults.
    action_dim: int = 32
    action_horizon: int = 50
    max_token_len: int = None  # type: ignore
    # Pi05 has two differences from Pi0:
    # - the state input is part of the discrete language tokens rather than a continuous input that is part of the suffix
    # - the action expert uses adaRMSNorm to inject the flow matching timestep
    pi05: bool = False
    # This config option is not used directly by the model, but it is read by the ModelTransformFactory.
    discrete_state_input: bool = None  # type: ignore
    train_spatial_augmentation: bool = True

    # Frozen Phase Query + learned-proposal Router action-conditioning adapter.
    # Disabled by default so official pi0/pi0.5 parameter trees are unchanged.
    por: bool = False
    por_num_slots: int = 16
    por_visual_dim: int = 2048
    por_geometry_dim: int = 8
    por_phase_dim: int = 4
    por_attention_dim: int = 256

    # One recurrent object-progress belief conditions both visual prefix tokens
    # and pi0.5's native action-expert adaptive RMSNorm path.
    object_progress_conditioning: bool = False
    object_progress_belief_dim: int = 256
    object_progress_num_slots: int = 16
    object_progress_num_roles: int = 3
    object_progress_visual_dim: int = 2048
    object_progress_geometry_dim: int = 8
    object_progress_attention_dim: int = 256
    object_progress_adarms_hidden_dim: int = 256
    object_progress_adarms_delta_cap: float = 0.1
    object_progress_consistency_weight: float = 0.01

    # Clean control adapter: consumes only phase probabilities, never object
    # proposals, geometry, Router probabilities, or tracking fields.
    phase_only: bool = False
    phase_only_phase_dim: int = 4
    phase_only_attention_dim: int = 256

    # Parameter-efficient Phase-aware MoE residual on action flow outputs.
    phase_moe: bool = False
    phase_moe_phase_dim: int = 4
    phase_moe_hidden_dim: int = 256
    phase_moe_expert_dim: int = 128
    phase_moe_experts_per_phase: int = 2
    phase_moe_phase_weight: float = 0.01
    phase_moe_route_weight: float = 0.02
    phase_moe_balance_weight: float = 1e-4

    # Guarded Phase-only residual. The pretrained policy stays fully frozen;
    # only this fixed-mixture residual branch is trainable.
    phase_guarded: bool = False
    phase_guarded_phase_dim: int = 4
    phase_guarded_hidden_dim: int = 128
    phase_guarded_expert_dim: int = 64
    phase_guarded_residual_cap: float = 0.1
    phase_guarded_consistency_weight: float = 0.01
    phase_guarded_uniform_dropout: float = 0.15

    # Centered low-rank Phase modulation on action tokens. Uniform Phase is an
    # exact bypass, including after the adapter has been trained.
    phase_token: bool = False
    phase_token_phase_dim: int = 4
    phase_token_rank: int = 32
    phase_token_residual_cap: float = 0.02
    phase_token_consistency_weight: float = 0.05
    phase_token_uniform_dropout: float = 0.15

    # Native temporal object-relation flow adapter. Disabled by default so the
    # released pi0/pi0.5 configurations retain their exact parameter tree.
    torfa: bool = False
    torfa_variant: Literal["legacy_v1", "sif_v1"] = "legacy_v1"
    torfa_num_perception_slots: int = 16
    torfa_num_action_slots: int = 8
    torfa_num_relations: int = 8
    torfa_history_frames: int = 3
    torfa_slot_iterations: int = 3
    torfa_flow_weight: float = 1.0
    torfa_structural_weight: float = 0.05
    torfa_box_l1_weight: float = 5.0
    torfa_box_giou_weight: float = 2.0
    torfa_objectness_weight: float = 1.0
    torfa_mask_bce_weight: float = 1.0
    torfa_mask_dice_weight: float = 1.0
    torfa_tracking_weight: float = 1.0
    torfa_relevance_weight: float = 1.0
    torfa_track_temperature: float = 0.1

    pytorch_compile_mode: str | None = "max-autotune"

    def __post_init__(self):
        if self.max_token_len is None:
            object.__setattr__(self, "max_token_len", 200 if self.pi05 else 48)
        if self.discrete_state_input is None:
            object.__setattr__(self, "discrete_state_input", self.pi05)
        if self.pytorch_compile_mode is not None:
            assert self.pytorch_compile_mode in [
                "default",
                "reduce-overhead",
                "max-autotune",
                "max-autotune-no-cudagraphs",
            ]
        if self.torfa_variant not in ("legacy_v1", "sif_v1"):
            raise ValueError(f"Unsupported TORFA variant: {self.torfa_variant!r}")
        if (
            sum(
                (
                    self.por,
                    self.object_progress_conditioning,
                    self.phase_only,
                    self.phase_moe,
                    self.phase_guarded,
                    self.phase_token,
                    self.torfa,
                )
            )
            > 1
        ):
            raise ValueError(
                "Object-progress conditioning and legacy POR/Phase/TORFA adapters cannot be enabled together"
            )
        if self.object_progress_conditioning and not self.pi05:
            raise ValueError("object_progress_conditioning requires pi05=True")
        if (
            min(
                self.por_num_slots,
                self.por_visual_dim,
                self.por_geometry_dim,
                self.por_phase_dim,
                self.por_attention_dim,
            )
            <= 0
        ):
            raise ValueError("POR dimensions must be positive")
        if min(self.phase_only_phase_dim, self.phase_only_attention_dim) <= 0:
            raise ValueError("Phase-only dimensions must be positive")
        if (
            min(
                self.object_progress_belief_dim,
                self.object_progress_num_slots,
                self.object_progress_num_roles,
                self.object_progress_visual_dim,
                self.object_progress_geometry_dim,
                self.object_progress_attention_dim,
                self.object_progress_adarms_hidden_dim,
            )
            <= 0
        ):
            raise ValueError("Object-progress conditioning dimensions must be positive")
        if self.object_progress_adarms_delta_cap <= 0.0:
            raise ValueError("object_progress_adarms_delta_cap must be positive")
        if self.object_progress_consistency_weight < 0.0:
            raise ValueError("object_progress_consistency_weight must be non-negative")
        if (
            min(
                self.phase_moe_phase_dim,
                self.phase_moe_hidden_dim,
                self.phase_moe_expert_dim,
                self.phase_moe_experts_per_phase,
            )
            <= 0
        ):
            raise ValueError("Phase-MoE dimensions must be positive")
        if (
            min(
                self.phase_guarded_phase_dim,
                self.phase_guarded_hidden_dim,
                self.phase_guarded_expert_dim,
            )
            <= 0
        ):
            raise ValueError("Phase-guarded dimensions must be positive")
        if self.phase_guarded_residual_cap <= 0.0:
            raise ValueError("phase_guarded_residual_cap must be positive")
        if self.phase_guarded_consistency_weight < 0.0:
            raise ValueError("phase_guarded_consistency_weight must be non-negative")
        if not 0.0 <= self.phase_guarded_uniform_dropout <= 1.0:
            raise ValueError("phase_guarded_uniform_dropout must be in [0, 1]")
        if min(self.phase_token_phase_dim, self.phase_token_rank) <= 0:
            raise ValueError("Phase-token dimensions must be positive")
        if self.phase_token_residual_cap <= 0.0:
            raise ValueError("phase_token_residual_cap must be positive")
        if self.phase_token_consistency_weight < 0.0:
            raise ValueError("phase_token_consistency_weight must be non-negative")
        if not 0.0 <= self.phase_token_uniform_dropout <= 1.0:
            raise ValueError("phase_token_uniform_dropout must be in [0, 1]")

    @property
    @override
    def model_type(self) -> _model.ModelType:
        if self.pi05:
            return _model.ModelType.PI05
        return _model.ModelType.PI0

    @override
    def create(self, rng: at.KeyArrayLike) -> "Pi0":
        from openpi.models.pi0 import Pi0

        return Pi0(self, rngs=nnx.Rngs(rng))

    @override
    def inputs_spec(self, *, batch_size: int = 1) -> tuple[_model.Observation, _model.Actions]:
        image_spec = jax.ShapeDtypeStruct([batch_size, *_model.IMAGE_RESOLUTION, 3], jnp.float32)
        image_mask_spec = jax.ShapeDtypeStruct([batch_size], jnp.bool_)

        with at.disable_typechecking():
            observation_spec = _model.Observation(
                images={
                    "base_0_rgb": image_spec,
                    "left_wrist_0_rgb": image_spec,
                    "right_wrist_0_rgb": image_spec,
                },
                image_masks={
                    "base_0_rgb": image_mask_spec,
                    "left_wrist_0_rgb": image_mask_spec,
                    "right_wrist_0_rgb": image_mask_spec,
                },
                state=jax.ShapeDtypeStruct([batch_size, self.action_dim], jnp.float32),
                por_visual_slots=(
                    jax.ShapeDtypeStruct([batch_size, self.por_num_slots, self.por_visual_dim], jnp.float16)
                    if self.por
                    else None
                ),
                por_geometry=(
                    jax.ShapeDtypeStruct([batch_size, self.por_num_slots, self.por_geometry_dim], jnp.float16)
                    if self.por
                    else None
                ),
                por_router_probabilities=(
                    jax.ShapeDtypeStruct([batch_size, self.por_num_slots], jnp.float16) if self.por else None
                ),
                por_phase_probabilities=(
                    jax.ShapeDtypeStruct(
                        [
                            batch_size,
                            self.phase_guarded_phase_dim
                            if self.phase_guarded
                            else self.phase_token_phase_dim
                            if self.phase_token
                            else self.phase_moe_phase_dim
                            if self.phase_moe
                            else self.phase_only_phase_dim
                            if self.phase_only
                            else self.por_phase_dim,
                        ],
                        jnp.float16,
                    )
                    if (self.por or self.phase_only or self.phase_moe or self.phase_guarded or self.phase_token)
                    else None
                ),
                por_proposal_mask=(
                    jax.ShapeDtypeStruct([batch_size, self.por_num_slots], jnp.bool_) if self.por else None
                ),
                progress_belief=(
                    jax.ShapeDtypeStruct([batch_size, self.object_progress_belief_dim], jnp.float16)
                    if self.object_progress_conditioning
                    else None
                ),
                progress_role_probabilities=(
                    jax.ShapeDtypeStruct(
                        [
                            batch_size,
                            self.object_progress_num_roles,
                            self.object_progress_num_slots + 1,
                        ],
                        jnp.float16,
                    )
                    if self.object_progress_conditioning
                    else None
                ),
                progress_visual_slots=(
                    jax.ShapeDtypeStruct(
                        [batch_size, self.object_progress_num_slots, self.object_progress_visual_dim],
                        jnp.float16,
                    )
                    if self.object_progress_conditioning
                    else None
                ),
                progress_geometry=(
                    jax.ShapeDtypeStruct(
                        [batch_size, self.object_progress_num_slots, self.object_progress_geometry_dim],
                        jnp.float16,
                    )
                    if self.object_progress_conditioning
                    else None
                ),
                progress_slot_mask=(
                    jax.ShapeDtypeStruct([batch_size, self.object_progress_num_slots], jnp.bool_)
                    if self.object_progress_conditioning
                    else None
                ),
                tokenized_prompt=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.int32),
                tokenized_prompt_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], bool),
            )
        action_spec = jax.ShapeDtypeStruct([batch_size, self.action_horizon, self.action_dim], jnp.float32)

        return observation_spec, action_spec

    def get_freeze_filter(self) -> nnx.filterlib.Filter:
        """Returns the freeze filter based on the model config."""
        if self.object_progress_conditioning:
            return nnx.Not(nnx_utils.PathRegex(".*object_progress_conditioner/.*"))
        if self.por:
            return nnx.Not(nnx_utils.PathRegex(".*por_adapter/.*"))
        if self.phase_only:
            return nnx.Not(nnx_utils.PathRegex(".*phase_only_adapter/.*"))
        if self.phase_moe:
            return nnx.Not(nnx_utils.PathRegex(".*phase_moe_adapter/.*"))
        if self.phase_guarded:
            return nnx.Not(nnx_utils.PathRegex(".*phase_guarded_adapter/.*"))
        if self.phase_token:
            return nnx.Not(nnx_utils.PathRegex(".*phase_token_adapter/.*"))
        filters = []
        has_lora = False
        gemma_params_filter = nnx_utils.PathRegex(".*llm.*")
        action_expert_params_filter = nnx_utils.PathRegex(".*llm.*_1.*")
        if "lora" in self.paligemma_variant:
            filters.append(
                gemma_params_filter,
            )
            if "lora" not in self.action_expert_variant:
                # If only freeze gemma params, exclude action expert params.
                filters.append(
                    nnx.Not(action_expert_params_filter),
                )
            has_lora = True
        elif "lora" in self.action_expert_variant:
            filters.append(
                action_expert_params_filter,
            )
            has_lora = True

        if has_lora:
            # If any lora is used, exclude all lora params.
            filters.append(
                nnx.Not(nnx_utils.PathRegex(".*lora.*")),
            )
        if not filters:
            return nnx.Nothing
        return nnx.All(*filters)
