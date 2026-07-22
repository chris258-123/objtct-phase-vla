"""Run the canonical guarded trainer for 100 steps without saving the frozen backbone."""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
from pathlib import Path
import time

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from train import train_step
from openpi.training import config as _config
from openpi.training import data_loader as _data_loader
from openpi.training import evidence as _evidence
from openpi.training import sharding
from openpi.training import train_state as _train_state


def save_adapter(path: Path, params: nnx.State, trainable_filter) -> None:
    adapter = params.filter(trainable_filter)
    arrays = {
        "/".join(str(part) for part in key): np.asarray(jax.device_get(variable.value))
        for key, variable in adapter.flat_state().items()
    }
    np.savez(path, **arrays)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=100)
    args = parser.parse_args()
    if args.steps <= 0:
        raise ValueError("steps must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    config = _config.get_config("phase_guarded_pi05_libero_matched_flow")
    if config.num_train_steps != 5_000 or config.batch_size != 8:
        raise ValueError("Guarded smoke must retain the formal 5k schedule and batch size 8")

    mesh = sharding.make_mesh(config.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    loader = _data_loader.create_data_loader(
        config,
        sharding=data_sharding,
        shuffle=True,
        num_batches=args.steps,
    )

    rng = jax.random.key(config.seed)
    train_rng, init_rng = jax.random.split(rng)
    state, state_sharding = _train_state.init_train_state(config, init_rng, mesh, resume=False)
    jax.block_until_ready(state)
    initial_trainable = _evidence.fingerprint_trainable_params(state.params, config.trainable_filter)
    initial_frozen = _evidence.fingerprint_frozen_params(state.params, config.freeze_filter)
    initial_ema_frozen = _evidence.fingerprint_frozen_params(state.ema_params, config.freeze_filter)
    save_adapter(args.output_dir / "adapter_step_0000.npz", state.params, config.trainable_filter)

    compiled_step = jax.jit(
        functools.partial(train_step, config),
        in_shardings=(replicated_sharding, state_sharding, data_sharding),
        out_shardings=(state_sharding, replicated_sharding),
        donate_argnums=(1,),
    )
    sample_digest = hashlib.sha256()
    metrics = []
    uniform_rows = 0
    predicted_rows = 0
    forbidden_non_null = set()
    started = time.perf_counter()
    for index, (observation, actions, metadata) in enumerate(loader.iter_with_metadata(), start=1):
        sample_digest.update(("\n".join(metadata.sample_ids) + "\n").encode())
        phase = np.asarray(jax.device_get(observation.por_phase_probabilities), dtype=np.float32)
        if phase.shape != (config.batch_size, 4) or not np.isfinite(phase).all():
            raise ValueError(f"Invalid Phase batch at step {index}: {phase.shape}")
        if not np.allclose(phase.sum(axis=-1), 1.0, atol=2e-3):
            raise ValueError(f"Non-normalized Phase batch at step {index}")
        is_uniform = np.all(np.isclose(phase, 0.25, atol=2e-3), axis=-1)
        uniform_rows += int(np.sum(is_uniform))
        predicted_rows += int(np.sum(~is_uniform))
        for field in (
            "por_visual_slots",
            "por_geometry",
            "por_router_probabilities",
            "por_proposal_mask",
            "object_boxes",
            "object_masks",
            "object_ids",
            "object_relevance",
            "object_mask_valid",
            "segmentation_history",
        ):
            if getattr(observation, field) is not None:
                forbidden_non_null.add(field)

        with sharding.set_mesh(mesh):
            state, info = compiled_step(train_rng, state, (observation, actions))
        scalar_metrics = _evidence.finite_scalar_metrics(info)
        scalar_metrics["state_step"] = int(state.step)
        metrics.append(scalar_metrics)
        if index == 1 or index % 20 == 0:
            print(
                f"step={index} loss={scalar_metrics['loss']:.6f} "
                f"grad={scalar_metrics['grad_norm']:.6f} "
                f"residual={scalar_metrics['phase_guarded_residual_rms']:.6f}",
                flush=True,
            )

    jax.block_until_ready(state)
    final_trainable = _evidence.fingerprint_trainable_params(state.params, config.trainable_filter)
    final_frozen = _evidence.fingerprint_frozen_params(state.params, config.freeze_filter)
    final_ema_frozen = _evidence.fingerprint_frozen_params(state.ema_params, config.freeze_filter)
    save_adapter(args.output_dir / f"adapter_step_{args.steps:04d}.npz", state.params, config.trainable_filter)

    residual_values = [entry["phase_guarded_residual_rms"] for entry in metrics]
    gates = {
        "completed_all_steps": len(metrics) == args.steps and int(state.step) == args.steps,
        "all_metrics_finite": all(np.isfinite(value) for entry in metrics for value in entry.values()),
        "adapter_updated": initial_trainable["sha256"] != final_trainable["sha256"],
        "frozen_parameters_unchanged": initial_frozen == final_frozen,
        "frozen_ema_parameters_unchanged": initial_ema_frozen == final_ema_frozen,
        "predicted_phase_rows_present": predicted_rows > 0,
        "phase_uniform_fallback_rows_present": uniform_rows > 0,
        "no_object_or_router_inputs": not forbidden_non_null,
        "residual_became_nonzero": max(residual_values) > 0.0,
        "residual_below_cap": max(residual_values) <= config.model.phase_guarded_residual_cap,
    }
    report = {
        "status": "PASS" if all(gates.values()) else "FAIL",
        "scope": "PHASE_GUARDED_CANONICAL_100_STEP_TRAINER_SMOKE_NO_ROLLOUT",
        "config": config.name,
        "steps": args.steps,
        "batch_size": config.batch_size,
        "seed": config.seed,
        "gates": gates,
        "initial_trainable": initial_trainable,
        "final_trainable": final_trainable,
        "initial_frozen": initial_frozen,
        "final_frozen": final_frozen,
        "initial_ema_frozen": initial_ema_frozen,
        "final_ema_frozen": final_ema_frozen,
        "predicted_phase_rows": predicted_rows,
        "uniform_phase_rows": uniform_rows,
        "forbidden_non_null_fields": sorted(forbidden_non_null),
        "sample_sequence_sha256": sample_digest.hexdigest(),
        "max_residual_rms": max(residual_values),
        "final_metrics": metrics[-1],
        "wall_seconds": time.perf_counter() - started,
        "test_rows_read": 0,
        "rollouts_run": 0,
    }
    args.output_dir.joinpath("report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
