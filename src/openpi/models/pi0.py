import logging

import einops
import flax.nnx as nnx
import flax.nnx.bridge as nnx_bridge
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import model as _model
from openpi.models import pi0_config
from openpi.models import sif as _sif
import openpi.models.gemma as _gemma
import openpi.models.siglip as _siglip
import openpi.models.torfa as _torfa
from openpi.shared import array_typing as at

logger = logging.getLogger("openpi")


def make_attn_mask(input_mask, mask_ar):
    """Adapted from big_vision.

    Tokens can attend to valid inputs tokens which have a cumulative mask_ar
    smaller or equal to theirs. This way `mask_ar` bool[?B, N] can be used to
    setup several types of attention, for example:

      [[1 1 1 1 1 1]]: pure causal attention.

      [[0 0 0 1 1 1]]: prefix-lm attention. The first 3 tokens can attend between
          themselves and the last 3 tokens have a causal attention. The first
          entry could also be a 1 without changing behaviour.

      [[1 0 1 0 1 0 0 1 0 0]]: causal attention between 4 blocks. Tokens of a
          block can attend all previous blocks and all tokens on the same block.

    Args:
      input_mask: bool[B, N] true if its part of the input, false if padding.
      mask_ar: bool[?B, N] mask that's true where previous tokens cannot depend on
        it and false where it shares the same attention mask as the previous token.
    """
    mask_ar = jnp.broadcast_to(mask_ar, input_mask.shape)
    cumsum = jnp.cumsum(mask_ar, axis=1)
    attn_mask = cumsum[:, None, :] <= cumsum[:, :, None]
    valid_mask = input_mask[:, None, :] * input_mask[:, :, None]
    return jnp.logical_and(attn_mask, valid_mask)


@at.typecheck
def posemb_sincos(
    pos: at.Real[at.Array, " b"], embedding_dim: int, min_period: float, max_period: float
) -> at.Float[at.Array, "b {embedding_dim}"]:
    """Computes sine-cosine positional embedding vectors for scalar positions."""
    if embedding_dim % 2 != 0:
        raise ValueError(f"embedding_dim ({embedding_dim}) must be divisible by 2")

    fraction = jnp.linspace(0.0, 1.0, embedding_dim // 2)
    period = min_period * (max_period / min_period) ** fraction
    sinusoid_input = jnp.einsum(
        "i,j->ij",
        pos,
        1.0 / period * 2 * jnp.pi,
        precision=jax.lax.Precision.HIGHEST,
    )
    return jnp.concatenate([jnp.sin(sinusoid_input), jnp.cos(sinusoid_input)], axis=-1)


class Pi0(_model.BaseModel):
    def __init__(self, config: pi0_config.Pi0Config, rngs: nnx.Rngs):
        super().__init__(config.action_dim, config.action_horizon, config.max_token_len)
        self.pi05 = config.pi05
        self.train_spatial_augmentation = config.train_spatial_augmentation
        paligemma_config = _gemma.get_config(config.paligemma_variant)
        action_expert_config = _gemma.get_config(config.action_expert_variant)
        # TODO: rewrite gemma in NNX. For now, use bridge.
        llm = nnx_bridge.ToNNX(
            _gemma.Module(
                configs=[paligemma_config, action_expert_config],
                embed_dtype=config.dtype,
                adarms=config.pi05,
            )
        )
        llm.lazy_init(rngs=rngs, method="init", use_adarms=[False, True] if config.pi05 else [False, False])
        img = nnx_bridge.ToNNX(
            _siglip.Module(
                num_classes=paligemma_config.width,
                variant="So400m/14",
                pool_type="none",
                scan=True,
                dtype_mm=config.dtype,
            )
        )
        img.lazy_init(next(iter(config.fake_obs().images.values())), train=False, rngs=rngs)
        self.PaliGemma = nnx.Dict(llm=llm, img=img)
        if not config.torfa:
            self.torfa = None
        elif config.torfa_variant == "legacy_v1":
            self.torfa = _torfa.TorfaPrefix(
                paligemma_config.width,
                num_perception_slots=config.torfa_num_perception_slots,
                num_action_slots=config.torfa_num_action_slots,
                num_relations=config.torfa_num_relations,
                slot_iterations=config.torfa_slot_iterations,
                residual_mode=config.torfa_residual_mode,
                rngs=rngs,
            )
        else:
            self.torfa = _sif.SifPrefix(
                paligemma_config.width,
                num_perception_slots=config.torfa_num_perception_slots,
                num_action_slots=config.torfa_num_action_slots,
                num_relations=config.torfa_num_relations,
                slot_iterations=config.torfa_slot_iterations,
                rngs=rngs,
            )
        self.torfa_variant = config.torfa_variant if config.torfa else None
        self.torfa_history_frames = config.torfa_history_frames
        self.torfa_flow_weight = config.torfa_flow_weight
        self.torfa_structural_weight = config.torfa_structural_weight
        self.torfa_box_l1_weight = config.torfa_box_l1_weight
        self.torfa_box_giou_weight = config.torfa_box_giou_weight
        self.torfa_objectness_weight = config.torfa_objectness_weight
        self.torfa_mask_bce_weight = config.torfa_mask_bce_weight
        self.torfa_mask_dice_weight = config.torfa_mask_dice_weight
        self.torfa_tracking_weight = config.torfa_tracking_weight
        self.torfa_relevance_weight = config.torfa_relevance_weight
        self.torfa_track_temperature = config.torfa_track_temperature
        self.action_in_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
        if config.pi05:
            self.time_mlp_in = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
            self.time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        else:
            self.state_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
            self.action_time_mlp_in = nnx.Linear(2 * action_expert_config.width, action_expert_config.width, rngs=rngs)
            self.action_time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        self.action_out_proj = nnx.Linear(action_expert_config.width, config.action_dim, rngs=rngs)

        # This attribute gets automatically set by model.train() and model.eval().
        self.deterministic = True

    def _embed_prefix_with_aux(self, obs: _model.Observation):
        input_mask = []
        ar_mask = []
        tokens = []
        temporal_tokens_by_view = {}
        dense_image_tokens = []
        dense_image_masks = []
        torfa_view_names = ("base_0_rgb", "left_wrist_0_rgb")
        # embed images
        for name in obs.images:
            image_tokens, _ = self.PaliGemma.img(obs.images[name], train=False)

            tokens.append(image_tokens)
            dense_image_tokens.append(image_tokens)
            image_token_mask = einops.repeat(
                obs.image_masks[name],
                "b -> b s",
                s=image_tokens.shape[1],
            )
            dense_image_masks.append(image_token_mask)
            if self.torfa is not None and name in torfa_view_names:
                if obs.image_history is not None and name in obs.image_history:
                    history = obs.image_history[name]
                    batch_size, num_frames = history.shape[:2]
                    if num_frames != self.torfa_history_frames:
                        raise ValueError(
                            f"TORFA expects {self.torfa_history_frames} history frames, got {num_frames} for {name}"
                        )
                    if num_frames > 1:
                        past = history[:, :-1]
                        past_tokens, _ = self.PaliGemma.img(
                            past.reshape((batch_size * (num_frames - 1), *past.shape[2:])), train=False
                        )
                        past_tokens = past_tokens.reshape((batch_size, num_frames - 1, -1, past_tokens.shape[-1]))
                        temporal_tokens_by_view[name] = jnp.concatenate([past_tokens, image_tokens[:, None]], axis=1)
                    else:
                        temporal_tokens_by_view[name] = image_tokens[:, None]
                else:
                    temporal_tokens_by_view[name] = jnp.repeat(
                        image_tokens[:, None, ...], self.torfa_history_frames, axis=1
                    )
            input_mask.append(image_token_mask)
            # image tokens attend to each other
            ar_mask += [False] * image_tokens.shape[1]

        # add language (aka tokenized inputs)
        language_tokens = None
        if obs.tokenized_prompt is not None:
            language_tokens = self.PaliGemma.llm(obs.tokenized_prompt, method="embed")
            tokens.append(language_tokens)
            input_mask.append(obs.tokenized_prompt_mask)
            # full attention between image and language inputs
            ar_mask += [False] * language_tokens.shape[1]
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        torfa_output = None
        if self.torfa is not None:
            temporal_visual_tokens = jnp.concatenate(
                [temporal_tokens_by_view[name] for name in torfa_view_names], axis=2
            )
            torfa_output = self.torfa(
                temporal_visual_tokens,
                language_tokens,
                obs.tokenized_prompt_mask,
                fusion_tokens=jnp.concatenate(dense_image_tokens, axis=1),
                fusion_mask=jnp.concatenate(dense_image_masks, axis=1),
            )
            # Dense image tokens query the 16 structured tokens. Prefix length,
            # attention topology, language tokens, and positions stay intact.
            tokens = tokens.at[:, : torfa_output.residual.shape[1], :].add(torfa_output.residual)
        return tokens, input_mask, ar_mask, torfa_output

    @at.typecheck
    def embed_prefix(
        self, obs: _model.Observation
    ) -> tuple[at.Float[at.Array, "b s emb"], at.Bool[at.Array, "b s"], at.Bool[at.Array, " s"]]:
        tokens, input_mask, ar_mask, _ = self._embed_prefix_with_aux(obs)
        return tokens, input_mask, ar_mask

    @at.typecheck
    def embed_suffix(
        self, obs: _model.Observation, noisy_actions: _model.Actions, timestep: at.Float[at.Array, " b"]
    ) -> tuple[
        at.Float[at.Array, "b s emb"],
        at.Bool[at.Array, "b s"],
        at.Bool[at.Array, " s"],
        at.Float[at.Array, "b emb"] | None,
    ]:
        input_mask = []
        ar_mask = []
        tokens = []
        if not self.pi05:
            # add a single state token
            state_token = self.state_proj(obs.state)[:, None, :]
            tokens.append(state_token)
            input_mask.append(jnp.ones((obs.state.shape[0], 1), dtype=jnp.bool_))
            # image/language inputs do not attend to state or actions
            ar_mask += [True]

        action_tokens = self.action_in_proj(noisy_actions)
        # embed timestep using sine-cosine positional encoding with sensitivity in the range [0, 1]
        time_emb = posemb_sincos(timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0)
        if self.pi05:
            # time MLP (for adaRMS)
            time_emb = self.time_mlp_in(time_emb)
            time_emb = nnx.swish(time_emb)
            time_emb = self.time_mlp_out(time_emb)
            time_emb = nnx.swish(time_emb)
            action_expert_tokens = action_tokens
            adarms_cond = time_emb
        else:
            # mix timestep + action information using an MLP (no adaRMS)
            time_tokens = einops.repeat(time_emb, "b emb -> b s emb", s=self.action_horizon)
            action_time_tokens = jnp.concatenate([action_tokens, time_tokens], axis=-1)
            action_time_tokens = self.action_time_mlp_in(action_time_tokens)
            action_time_tokens = nnx.swish(action_time_tokens)
            action_time_tokens = self.action_time_mlp_out(action_time_tokens)
            action_expert_tokens = action_time_tokens
            adarms_cond = None
        tokens.append(action_expert_tokens)
        input_mask.append(jnp.ones(action_expert_tokens.shape[:2], dtype=jnp.bool_))
        # image/language/state inputs do not attend to action tokens
        ar_mask += [True] + ([False] * (self.action_horizon - 1))
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask, adarms_cond

    def _compute_loss_impl(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        actions: _model.Actions,
        *,
        train: bool = False,
        noise: _model.Actions | None = None,
        time: at.Float[at.Array, "*b"] | None = None,
    ) -> tuple[at.Float[at.Array, "*b ah"], dict[str, at.Array]]:
        preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
        # TORFA labels are defined in the unaugmented camera geometry. Spatial
        # augmentation is disabled until boxes and masks share one transform.
        observation = _model.preprocess_observation(
            preprocess_rng,
            observation,
            train=train and self.train_spatial_augmentation,
        )

        prefix_tokens, prefix_mask, prefix_ar_mask, torfa_output = self._embed_prefix_with_aux(observation)
        structural_loss = jnp.asarray(0.0, dtype=jnp.float32)
        diagnostics: dict[str, at.Array] = {}
        if self.torfa is not None:
            assert torfa_output is not None
            if self.torfa_structural_weight > 0.0:
                required_labels = {
                    "object_boxes": observation.object_boxes,
                    "object_masks": observation.object_masks,
                    "object_ids": observation.object_ids,
                    "object_relevance": observation.object_relevance,
                    "object_mask_valid": observation.object_mask_valid,
                    "segmentation_history": observation.segmentation_history,
                }
                if self.torfa_variant == "sif_v1":
                    required_labels["structural_domain_valid"] = observation.structural_domain_valid
                missing_labels = [name for name, value in required_labels.items() if value is None]
                if missing_labels:
                    raise ValueError(f"TORFA Stage 1 requires structural labels: {', '.join(missing_labels)}")
            structural_kwargs = {
                "object_boxes": observation.object_boxes,
                "object_masks": observation.object_masks,
                "object_ids": observation.object_ids,
                "object_relevance": observation.object_relevance,
                "object_mask_valid": observation.object_mask_valid,
                "segmentation_history": observation.segmentation_history,
                "track_temperature": self.torfa_track_temperature,
            }
            if self.torfa_variant == "sif_v1":
                structural_kwargs["structural_domain_valid"] = observation.structural_domain_valid
            if train:
                structural_losses = self.torfa.structural_losses(torfa_output, **structural_kwargs)
                structural_metrics = {}
            else:
                structural_losses, structural_metrics = self.torfa.structural_losses_and_metrics(
                    torfa_output, **structural_kwargs
                )
            if self.torfa_variant == "sif_v1":
                structural_loss = (
                    self.torfa_box_l1_weight * structural_losses["box_l1"]
                    + self.torfa_box_giou_weight * structural_losses["box_giou"]
                    + self.torfa_objectness_weight * structural_losses["presence_bce"]
                    + self.torfa_mask_bce_weight * structural_losses["field_ce"]
                    + self.torfa_mask_dice_weight * structural_losses["field_dice"]
                    + self.torfa_tracking_weight * structural_losses["identity_infonce"]
                    + self.torfa_relevance_weight * structural_losses["relevance_bce"]
                )
            else:
                structural_loss = (
                    self.torfa_box_l1_weight * structural_losses["box_l1"]
                    + self.torfa_box_giou_weight * structural_losses["box_giou"]
                    + self.torfa_objectness_weight * structural_losses["objectness"]
                    + self.torfa_mask_bce_weight * structural_losses["mask_bce"]
                    + self.torfa_mask_dice_weight * structural_losses["mask_dice"]
                    + self.torfa_tracking_weight * structural_losses["tracking"]
                    + self.torfa_relevance_weight * structural_losses["relevance"]
                )
            diagnostics = {f"torfa_{name}_loss": value for name, value in structural_losses.items()}
            diagnostics.update({f"torfa_{name}": value for name, value in structural_metrics.items()})
            effective_residual_rms = jnp.sqrt(jnp.mean(jnp.square(torfa_output.residual.astype(jnp.float32))))
            diagnostics.update(
                {
                    "torfa_structural_loss": structural_loss,
                    "torfa_residual_rms": effective_residual_rms,
                    "torfa_residual_max_abs": jnp.max(jnp.abs(torfa_output.residual.astype(jnp.float32))),
                    "torfa_structured_rms": jnp.sqrt(jnp.mean(jnp.square(torfa_output.structured.astype(jnp.float32)))),
                }
            )
            if isinstance(torfa_output, _torfa.TorfaOutput):
                diagnostics.update(
                    {
                        "torfa_raw_residual_rms": torfa_output.raw_residual_rms,
                        "torfa_effective_residual_rms": torfa_output.effective_residual_rms,
                        "torfa_base_token_rms": torfa_output.base_token_rms,
                        "torfa_effective_base_rms_ratio": torfa_output.effective_residual_rms
                        / jnp.maximum(torfa_output.base_token_rms, 1e-6),
                        "torfa_residual_gate": torfa_output.residual_gate,
                    }
                )

        batch_shape = actions.shape[:-2]
        if self.torfa is not None and self.torfa_flow_weight == 0.0:
            total_loss = self.torfa_structural_weight * structural_loss
            diagnostics.update(
                {
                    "torfa_flow_loss": jnp.asarray(0.0, dtype=jnp.float32),
                    "torfa_total_loss": total_loss,
                }
            )
            return jnp.broadcast_to(total_loss, (*batch_shape, self.action_horizon)), diagnostics

        if noise is None:
            noise = jax.random.normal(noise_rng, actions.shape)
        if time is None:
            time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
        time_expanded = time[..., None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        # one big forward pass of prefix + suffix at once
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation, x_t, time)
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        attn_mask = make_attn_mask(input_mask, ar_mask)
        positions = jnp.cumsum(input_mask, axis=1) - 1
        (prefix_out, suffix_out), _ = self.PaliGemma.llm(
            [prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions, adarms_cond=[None, adarms_cond]
        )
        v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])

        flow_loss = jnp.mean(jnp.square(v_t - u_t), axis=-1)
        pure_flow_loss = jnp.mean(flow_loss)
        if self.torfa is not None:
            flow_loss = self.torfa_flow_weight * flow_loss + self.torfa_structural_weight * structural_loss
            diagnostics.update(
                {
                    "torfa_flow_loss": pure_flow_loss,
                    "torfa_total_loss": jnp.mean(flow_loss),
                }
            )
            if not train:
                diagnostics["torfa_flow_loss_per_window"] = jnp.mean(jnp.square(v_t - u_t), axis=(-2, -1))
        return flow_loss, diagnostics

    @override
    def compute_loss(
        self, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions, *, train: bool = False
    ) -> at.Float[at.Array, "*b ah"]:
        flow_loss, _ = self._compute_loss_impl(rng, observation, actions, train=train)
        return flow_loss

    def compute_loss_with_diagnostics(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        actions: _model.Actions,
        *,
        train: bool = False,
        noise: _model.Actions | None = None,
        time: at.Float[at.Array, "*b"] | None = None,
    ) -> tuple[at.Float[at.Array, "*b ah"], dict[str, at.Array]]:
        return self._compute_loss_impl(rng, observation, actions, train=train, noise=noise, time=time)

    @override
    def sample_actions(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        num_steps: int | at.Int[at.Array, ""] = 10,
        noise: at.Float[at.Array, "b ah ad"] | None = None,
    ) -> _model.Actions:
        observation = _model.preprocess_observation(None, observation, train=False)
        # note that we use the convention more common in diffusion literature, where t=1 is noise and t=0 is the target
        # distribution. yes, this is the opposite of the pi0 paper, and I'm sorry.
        dt = -1.0 / num_steps
        batch_size = observation.state.shape[0]
        if noise is None:
            noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))

        # first fill KV cache with a forward pass of the prefix
        prefix_tokens, prefix_mask, prefix_ar_mask, _ = self._embed_prefix_with_aux(observation)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)

        def step(carry):
            x_t, time = carry
            suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
                observation, x_t, jnp.broadcast_to(time, batch_size)
            )
            # `suffix_attn_mask` is shape (b, suffix_len, suffix_len) indicating how the suffix tokens can attend to each
            # other
            suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
            # `prefix_attn_mask` is shape (b, suffix_len, prefix_len) indicating how the suffix tokens can attend to the
            # prefix tokens
            prefix_attn_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
            # `combined_mask` is shape (b, suffix_len, prefix_len + suffix_len) indicating how the suffix tokens (which
            # generate the queries) can attend to the full prefix + suffix sequence (which generates the keys and values)
            full_attn_mask = jnp.concatenate([prefix_attn_mask, suffix_attn_mask], axis=-1)
            assert full_attn_mask.shape == (
                batch_size,
                suffix_tokens.shape[1],
                prefix_tokens.shape[1] + suffix_tokens.shape[1],
            )
            # `positions` is shape (b, suffix_len) indicating the positions of the suffix tokens
            positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1

            (prefix_out, suffix_out), _ = self.PaliGemma.llm(
                [None, suffix_tokens],
                mask=full_attn_mask,
                positions=positions,
                kv_cache=kv_cache,
                adarms_cond=[None, adarms_cond],
            )
            assert prefix_out is None
            v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])

            return x_t + dt * v_t, time + dt

        def cond(carry):
            x_t, time = carry
            # robust to floating-point error
            return time >= -dt / 2

        x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
        return x_0
