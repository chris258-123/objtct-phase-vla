"""GPU smoke for the Phase-MoE pi0.5 action residual."""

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
        phase_moe=True,
    )
    params = _model.restore_params(args.checkpoint, dtype=jnp.bfloat16)
    observation = phase_config.fake_obs(1)
    actions = phase_config.fake_act(1)
    noise = jax.random.normal(jax.random.key(11), actions.shape)
    flow_time = jnp.asarray([0.37], dtype=jnp.float32)

    baseline = baseline_config.load(params)
    baseline_loss = np.asarray(
        jax.device_get(
            baseline.compute_loss_with_diagnostics(
                jax.random.key(12), observation, actions, noise=noise, time=flow_time
            )[0]
        )
    )
    baseline_actions = np.asarray(
        jax.device_get(baseline.sample_actions(jax.random.key(13), observation, noise=noise, num_steps=1))
    )
    del baseline
    gc.collect()
    jax.clear_caches()

    model = phase_config.load(params, allow_missing_optional_adapter_params=True)
    phase_loss = model.compute_loss_with_diagnostics(
        jax.random.key(12), observation, actions, noise=noise, time=flow_time
    )[0]
    phase_actions = model.sample_actions(jax.random.key(13), observation, noise=noise, num_steps=1)
    jax.block_until_ready(phase_actions)
    equality = {
        "loss_max_abs_error": max_abs(baseline_loss, phase_loss),
        "action_max_abs_error": max_abs(baseline_actions, phase_actions),
    }

    assert model.phase_moe_adapter is not None
    model.phase_moe_adapter.expert_output_kernel.value = (
        jax.random.normal(jax.random.key(14), model.phase_moe_adapter.expert_output_kernel.shape) * 1e-4
    )
    trainable_filter = nnx.All(nnx.Param, nnx.Not(phase_config.get_freeze_filter()))

    def loss_fn(candidate):
        return jnp.mean(
            candidate.compute_loss_with_diagnostics(
                jax.random.key(15), observation, actions, train=False, noise=noise, time=flow_time
            )[0]
        )

    backward_loss, gradients = nnx.jit(
        nnx.value_and_grad(loss_fn, argnums=nnx.DiffState(0, trainable_filter))
    )(model)
    jax.block_until_ready(backward_loss)
    paths = ["/".join(str(part) for part in path) for path in gradients.flat_state()]
    leaves = [variable.value for _, variable in gradients.flat_state().items()]
    gates = {
        "zero_init_loss_exact": equality["loss_max_abs_error"] == 0.0,
        "zero_init_action_exact": equality["action_max_abs_error"] == 0.0,
        "backward_loss_finite": bool(jnp.isfinite(backward_loss)),
        "gradients_finite": all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in leaves),
        "gradient_nonzero": any(bool(jnp.any(leaf != 0.0)) for leaf in leaves),
        "gradients_only_phase_moe_adapter": bool(paths) and all("phase_moe_adapter" in path for path in paths),
        "expert_gradient_path": any("expert_" in path for path in paths),
        "router_gradient_path": any("router" in path for path in paths),
    }
    report = {
        "status": "PASS" if all(gates.values()) else "FAIL",
        "scope": "PHASE_MOE_ZERO_INIT_AND_GRADIENT_SMOKE_NO_ACTION_QUALITY_CLAIM",
        "device": [str(device) for device in jax.devices()],
        "gates": gates,
        **equality,
        "backward_loss": float(backward_loss),
        "gradient_paths": paths,
        "test_rows_read": 0,
        "rollouts_run": 0,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
