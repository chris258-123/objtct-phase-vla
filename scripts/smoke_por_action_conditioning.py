"""Blackwell smoke for zero-init POR integration with the released pi0.5 checkpoint."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import flax.nnx as nnx
import jax
import jax.numpy as jnp

from openpi.models import model as _model
from openpi.models import pi0_config
from openpi.shared import nnx_utils


def max_abs_difference(left: jax.Array, right: jax.Array) -> float:
    return float(jax.device_get(jnp.max(jnp.abs(left.astype(jnp.float32) - right.astype(jnp.float32)))))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    baseline_config = pi0_config.Pi0Config(
        pi05=True,
        action_horizon=10,
        discrete_state_input=False,
        train_spatial_augmentation=False,
    )
    por_config = pi0_config.Pi0Config(
        pi05=True,
        action_horizon=10,
        discrete_state_input=False,
        train_spatial_augmentation=False,
        por=True,
    )
    params = _model.restore_params(args.checkpoint, dtype=jnp.bfloat16)
    baseline = baseline_config.load(params)
    por_model = por_config.load(params, allow_missing_optional_adapter_params=True)
    observation = por_config.fake_obs(1)
    actions = por_config.fake_act(1)
    noise = jax.random.normal(jax.random.key(11), actions.shape)
    time = jnp.asarray([0.37], dtype=jnp.float32)

    baseline_prefix = baseline.embed_prefix(observation)[0]
    por_prefix = por_model.embed_prefix(observation)[0]
    baseline_loss, _ = baseline.compute_loss_with_diagnostics(
        jax.random.key(12), observation, actions, noise=noise, time=time
    )
    por_loss, _ = por_model.compute_loss_with_diagnostics(
        jax.random.key(13), observation, actions, noise=noise, time=time
    )
    baseline_actions = baseline.sample_actions(jax.random.key(14), observation, noise=noise, num_steps=1)
    por_actions = por_model.sample_actions(jax.random.key(15), observation, noise=noise, num_steps=1)
    jax.block_until_ready(por_actions)
    equality = {
        "prefix_max_abs_error": max_abs_difference(baseline_prefix, por_prefix),
        "loss_max_abs_error": max_abs_difference(baseline_loss, por_loss),
        "action_max_abs_error": max_abs_difference(baseline_actions, por_actions),
    }

    del baseline, baseline_prefix, baseline_loss, baseline_actions
    gc.collect()
    assert por_model.por_adapter is not None
    por_model.por_adapter.output.kernel.value = (
        jax.random.normal(jax.random.key(16), por_model.por_adapter.output.kernel.shape) * 1e-4
    )
    trainable_filter = nnx.All(nnx.Param, nnx_utils.PathRegex(".*por_adapter/.*"))

    def loss_fn(model):
        loss, _ = model.compute_loss_with_diagnostics(
            jax.random.key(17),
            observation,
            actions,
            train=False,
            noise=noise,
            time=time,
        )
        return jnp.mean(loss)

    gradient_fn = nnx.jit(nnx.value_and_grad(loss_fn, argnums=nnx.DiffState(0, trainable_filter)))
    backward_loss, gradients = gradient_fn(por_model)
    jax.block_until_ready(backward_loss)
    gradient_leaves = [variable.value for _, variable in gradients.flat_state().items()]
    gradient_paths = ["/".join(str(part) for part in path) for path in gradients.flat_state()]
    gradient_finite = all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in gradient_leaves)
    gradient_nonzero = any(bool(jnp.any(leaf != 0.0)) for leaf in gradient_leaves)
    gradients_only_por = bool(gradient_paths) and all("por_adapter" in path for path in gradient_paths)

    gates = {
        "zero_init_prefix_exact": equality["prefix_max_abs_error"] == 0.0,
        "zero_init_loss_exact": equality["loss_max_abs_error"] == 0.0,
        "zero_init_action_exact": equality["action_max_abs_error"] == 0.0,
        "compiled_backward_loss_finite": bool(jnp.isfinite(backward_loss)),
        "adapter_gradients_finite": gradient_finite,
        "adapter_gradient_nonzero": gradient_nonzero,
        "gradients_only_por_adapter": gradients_only_por,
    }
    report = {
        "status": "PASS" if all(gates.values()) else "FAIL",
        "device": [str(device) for device in jax.devices()],
        "checkpoint": str(args.checkpoint.resolve()),
        "gates": gates,
        **equality,
        "compiled_backward_loss": float(backward_loss),
        "gradient_leaf_count": len(gradient_leaves),
        "gradient_paths": gradient_paths,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(report, indent=2, sort_keys=True))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
