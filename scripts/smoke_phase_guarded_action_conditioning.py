"""GPU smoke for the guarded Phase-only residual on a frozen pi0.5 checkpoint."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path

import flax.traverse_util
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from openpi.models import pi0_config
from openpi.training import weight_loaders


def max_abs(left, right) -> float:
    return float(jax.device_get(jnp.max(jnp.abs(left.astype(jnp.float32) - right.astype(jnp.float32)))))


def parameter_fingerprint(params, *, excluded_prefix: str | None = None) -> tuple[str, int]:
    digest = hashlib.sha256()
    leaves = 0
    for path, value in sorted(flax.traverse_util.flatten_dict(params, sep="/").items()):
        if excluded_prefix is not None and path.startswith(excluded_prefix):
            continue
        array = np.asarray(value)
        digest.update(path.encode())
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes(order="C"))
        leaves += 1
    return digest.hexdigest(), leaves


def load_with_training_loader(config, checkpoint: Path, *, missing_regex: str):
    initialized = config.create(jax.random.key(64))
    _, initialized_state = nnx.split(initialized)
    merged_params = weight_loaders.CheckpointWeightLoader(
        str(checkpoint), missing_regex=missing_regex
    ).load(initialized_state.to_pure_dict())
    del initialized, initialized_state
    return config.load(merged_params), merged_params


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    baseline_config = pi0_config.Pi0Config(
        pi05=True, action_horizon=10, discrete_state_input=False, train_spatial_augmentation=False
    )
    guarded_config = pi0_config.Pi0Config(
        pi05=True,
        action_horizon=10,
        discrete_state_input=False,
        train_spatial_augmentation=False,
        phase_guarded=True,
    )
    baseline, baseline_params = load_with_training_loader(
        baseline_config, args.checkpoint, missing_regex=r"(?!)"
    )
    baseline_fingerprint, baseline_leaf_count = parameter_fingerprint(baseline_params)
    observation = guarded_config.fake_obs(1)
    actions = guarded_config.fake_act(1)
    noise = jax.random.normal(jax.random.key(61), actions.shape)
    flow_time = jnp.asarray([0.37], dtype=jnp.float32)

    baseline_loss = np.asarray(
        jax.device_get(
            baseline.compute_loss_with_diagnostics(
                jax.random.key(62), observation, actions, noise=noise, time=flow_time
            )[0]
        )
    )
    baseline_actions = np.asarray(
        jax.device_get(baseline.sample_actions(jax.random.key(63), observation, noise=noise, num_steps=1))
    )
    del baseline, baseline_params
    gc.collect()
    jax.clear_caches()

    guarded, guarded_params = load_with_training_loader(
        guarded_config, args.checkpoint, missing_regex=".*phase_guarded_adapter.*"
    )
    guarded_base_fingerprint, guarded_base_leaf_count = parameter_fingerprint(
        guarded_params, excluded_prefix="phase_guarded_adapter/"
    )
    del guarded_params
    guarded_loss, diagnostics = guarded.compute_loss_with_diagnostics(
        jax.random.key(62), observation, actions, noise=noise, time=flow_time
    )
    guarded_actions = guarded.sample_actions(jax.random.key(63), observation, noise=noise, num_steps=1)
    jax.block_until_ready(guarded_actions)
    equality = {
        "loss_max_abs_error": max_abs(baseline_loss, guarded_loss),
        "action_max_abs_error": max_abs(baseline_actions, guarded_actions),
        "residual_rms_at_init": float(jax.device_get(diagnostics["phase_guarded_residual_rms"])),
    }

    assert guarded.phase_guarded_adapter is not None
    guarded.phase_guarded_adapter.expert_output_kernel.value = (
        jax.random.normal(
            jax.random.key(65), guarded.phase_guarded_adapter.expert_output_kernel.value.shape
        )
        * 1e-4
    )
    trainable_filter = nnx.All(nnx.Param, nnx.Not(guarded_config.get_freeze_filter()))

    def loss_fn(candidate):
        return jnp.mean(
            candidate.compute_loss_with_diagnostics(
                jax.random.key(66), observation, actions, train=False, noise=noise, time=flow_time
            )[0]
        )

    backward_loss, gradients = nnx.jit(
        nnx.value_and_grad(loss_fn, argnums=nnx.DiffState(0, trainable_filter))
    )(guarded)
    jax.block_until_ready(backward_loss)
    gradient_paths = ["/".join(str(part) for part in path) for path in gradients.flat_state()]
    gradient_leaves = [variable.value for _, variable in gradients.flat_state().items()]
    gates = {
        "zero_init_loss_exact": equality["loss_max_abs_error"] == 0.0,
        "zero_init_action_within_1e_5": equality["action_max_abs_error"] <= 1e-5,
        "zero_init_residual_exact": equality["residual_rms_at_init"] == 0.0,
        "base_parameters_exact": baseline_fingerprint == guarded_base_fingerprint
        and baseline_leaf_count == guarded_base_leaf_count,
        "backward_loss_finite": bool(jnp.isfinite(backward_loss)),
        "gradients_finite": all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in gradient_leaves),
        "gradient_nonzero": any(bool(jnp.any(leaf != 0.0)) for leaf in gradient_leaves),
        "gradients_only_phase_guarded_adapter": bool(gradient_paths)
        and all("phase_guarded_adapter" in path for path in gradient_paths),
    }
    report = {
        "status": "PASS" if all(gates.values()) else "FAIL",
        "scope": "PHASE_GUARDED_ZERO_INIT_AND_GRADIENT_SMOKE_NO_ACTION_QUALITY_CLAIM",
        "device": [str(device) for device in jax.devices()],
        "checkpoint": str(args.checkpoint.resolve()),
        "baseline_parameter_fingerprint": baseline_fingerprint,
        "guarded_base_parameter_fingerprint": guarded_base_fingerprint,
        "baseline_parameter_leaf_count": baseline_leaf_count,
        "guarded_base_parameter_leaf_count": guarded_base_leaf_count,
        "gates": gates,
        **equality,
        "backward_loss": float(backward_loss),
        "gradient_paths": gradient_paths,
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
