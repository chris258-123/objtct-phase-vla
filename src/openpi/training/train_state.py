"""Canonical JIT boundary for initializing OpenPI training state."""

import dataclasses
from typing import Any

import flax.nnx as nnx
import flax.traverse_util as traverse_util
import jax
import jax.numpy as jnp

from openpi.models import sif_manifest
import openpi.shared.array_typing as at
import openpi.shared.nnx_utils as nnx_utils
import openpi.training.config as _config
import openpi.training.optimizer as _optimizer
import openpi.training.sharding as sharding
import openpi.training.utils as training_utils
import openpi.training.weight_loaders as _weight_loaders


def _create_model_with_sif_v1_canonical_common(
    config: _config.TrainConfig,
    model_rng: at.KeyArrayLike,
) -> nnx.Module:
    loader = config.weight_loader
    if not isinstance(loader, _weight_loaders.SifV1CheckpointWeightLoader):
        return config.model.create(model_rng)
    if not getattr(config.model, "torfa", False):
        raise ValueError("SIF v1 checkpoint loading requires an enabled TORFA adapter")
    if getattr(config.model, "torfa_variant", None) != loader.variant:
        raise ValueError("SIF v1 model and checkpoint-loader variants differ")

    legacy_config = dataclasses.replace(config.model, torfa_variant="legacy_v1")
    canonical_legacy = legacy_config.create(model_rng)
    target = canonical_legacy if loader.variant == "legacy_v1" else config.model.create(model_rng)
    canonical_params = nnx.state(canonical_legacy, nnx.Param).to_pure_dict()
    graphdef, target_state = nnx.split(target)
    merged_params = sif_manifest.merge_canonical_common_params(
        canonical_params,
        target_state.to_pure_dict(),
        loader.variant,
    )
    target_state.replace_by_pure_dict(merged_params)
    return nnx.merge(graphdef, target_state)


def _load_weights_and_validate(loader: _weight_loaders.WeightLoader, params_shape: at.Params) -> at.Params:
    loaded_params = loader.load(params_shape)
    at.check_pytree_equality(expected=params_shape, got=loaded_params, check_shapes=True, check_dtypes=True)
    return traverse_util.unflatten_dict(
        {
            key: value
            for key, value in traverse_util.flatten_dict(loaded_params).items()
            if not isinstance(value, jax.ShapeDtypeStruct)
        }
    )


@at.typecheck
def init_train_state(
    config: _config.TrainConfig,
    init_rng: at.KeyArrayLike,
    mesh: jax.sharding.Mesh,
    *,
    resume: bool,
) -> tuple[training_utils.TrainState, Any]:
    """Initialize model, weights, optimizer, and sharding under one canonical JIT."""
    tx = _optimizer.create_optimizer(config.optimizer, config.lr_schedule, weight_decay_mask=None)

    def init(rng: at.KeyArrayLike, partial_params: at.Params | None = None) -> training_utils.TrainState:
        rng, model_rng = jax.random.split(rng)
        model = _create_model_with_sif_v1_canonical_common(config, model_rng)

        if partial_params is not None:
            graphdef, state = nnx.split(model)
            state.replace_by_pure_dict(partial_params)
            model = nnx.merge(graphdef, state)

        params = nnx.state(model)
        params = nnx_utils.state_map(
            params, config.freeze_filter, lambda param: param.replace(param.value.astype(jnp.bfloat16))
        )

        return training_utils.TrainState(
            step=0,
            params=params,
            model_def=nnx.graphdef(model),
            tx=tx,
            opt_state=tx.init(params.filter(config.trainable_filter)),
            ema_decay=config.ema_decay,
            ema_params=None if config.ema_decay is None else params,
        )

    train_state_shape = jax.eval_shape(init, init_rng)
    state_sharding = sharding.fsdp_sharding(train_state_shape, mesh, log=True)

    if resume:
        return train_state_shape, state_sharding

    partial_params = _load_weights_and_validate(config.weight_loader, train_state_shape.params.to_pure_dict())
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    train_state = jax.jit(
        init,
        donate_argnums=(1,),
        in_shardings=replicated_sharding,
        out_shardings=state_sharding,
    )(init_rng, partial_params)
    return train_state, state_sharding
