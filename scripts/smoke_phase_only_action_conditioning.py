"""GPU smoke for the clean Phase-only pi0.5 adapter."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from openpi.models import model as _model
from openpi.models import pi0_config
from openpi.shared import nnx_utils


def max_abs(left, right) -> float:
    return float(jax.device_get(jnp.max(jnp.abs(left.astype(jnp.float32) - right.astype(jnp.float32)))))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    baseline_config = pi0_config.Pi0Config(
        pi05=True, action_horizon=10, discrete_state_input=False, train_spatial_augmentation=False
    )
    phase_config = pi0_config.Pi0Config(
        pi05=True,
        action_horizon=10,
        discrete_state_input=False,
        train_spatial_augmentation=False,
        phase_only=True,
    )
    params = _model.restore_params(args.checkpoint, dtype=jnp.bfloat16)
    baseline = baseline_config.load(params)
    observation = phase_config.fake_obs(1)
    actions = phase_config.fake_act(1)
    noise = jax.random.normal(jax.random.key(11), actions.shape)
    time = jnp.asarray([0.37], dtype=jnp.float32)

    # Keep only one complete pi0.5 model resident on the GPU at a time. The
    # official outputs are copied to host memory before loading the adapter
    # variant; retaining both models can exceed Blackwell allocator limits.
    baseline_prefix = np.asarray(jax.device_get(baseline.embed_prefix(observation)[0]))
    baseline_loss = np.asarray(
        jax.device_get(
            baseline.compute_loss_with_diagnostics(
                jax.random.key(12), observation, actions, noise=noise, time=time
            )[0]
        )
    )
    baseline_actions = np.asarray(
        jax.device_get(baseline.sample_actions(jax.random.key(14), observation, noise=noise, num_steps=1))
    )
    del baseline
    gc.collect()
    jax.clear_caches()

    phase_model = phase_config.load(params, allow_missing_optional_adapter_params=True)
    phase_prefix = phase_model.embed_prefix(observation)[0]
    phase_loss = phase_model.compute_loss_with_diagnostics(jax.random.key(13), observation, actions, noise=noise, time=time)[0]
    phase_actions = phase_model.sample_actions(jax.random.key(15), observation, noise=noise, num_steps=1)
    jax.block_until_ready(phase_actions)
    equality = {
        "prefix_max_abs_error": max_abs(baseline_prefix, phase_prefix),
        "loss_max_abs_error": max_abs(baseline_loss, phase_loss),
        "action_max_abs_error": max_abs(baseline_actions, phase_actions),
    }
    del baseline_prefix, baseline_loss, baseline_actions
    gc.collect()

    assert phase_model.phase_only_adapter is not None
    phase_model.phase_only_adapter.output.kernel.value = (
        jax.random.normal(jax.random.key(16), phase_model.phase_only_adapter.output.kernel.shape) * 1e-4
    )
    trainable_filter = nnx.All(nnx.Param, nnx_utils.PathRegex(".*phase_only_adapter/.*"))

    def loss_fn(model):
        return jnp.mean(
            model.compute_loss_with_diagnostics(
                jax.random.key(17), observation, actions, train=False, noise=noise, time=time
            )[0]
        )

    gradient_fn = nnx.jit(nnx.value_and_grad(loss_fn, argnums=nnx.DiffState(0, trainable_filter)))
    backward_loss, gradients = gradient_fn(phase_model)
    jax.block_until_ready(backward_loss)
    gradient_leaves = [variable.value for _, variable in gradients.flat_state().items()]
    gradient_paths = ["/".join(str(part) for part in path) for path in gradients.flat_state()]
    gates = {
        "zero_init_prefix_exact": equality["prefix_max_abs_error"] == 0.0,
        "zero_init_loss_exact": equality["loss_max_abs_error"] == 0.0,
        "zero_init_action_exact": equality["action_max_abs_error"] == 0.0,
        "compiled_backward_loss_finite": bool(jnp.isfinite(backward_loss)),
        "adapter_gradients_finite": all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in gradient_leaves),
        "adapter_gradient_nonzero": any(bool(jnp.any(leaf != 0.0)) for leaf in gradient_leaves),
        "gradients_only_phase_only_adapter": bool(gradient_paths)
        and all("phase_only_adapter" in path for path in gradient_paths),
    }
    report = {
        "status": "PASS" if all(gates.values()) else "FAIL",
        "scope": "PHASE_ONLY_ZERO_INIT_AND_GRADIENT_SMOKE_NO_ACTION_QUALITY_CLAIM",
        "device": [str(device) for device in jax.devices()],
        "checkpoint": str(args.checkpoint.resolve()),
        "gates": gates,
        **equality,
        "compiled_backward_loss": float(backward_loss),
        "gradient_paths": gradient_paths,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
