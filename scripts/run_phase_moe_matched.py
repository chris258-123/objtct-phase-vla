"""Train one Phase-MoE adapter and evaluate same weights under Phase interventions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from openpi.models import model as _model
from openpi.models import pi0_config

import run_phase_only_matched as base


def model_config() -> pi0_config.Pi0Config:
    return pi0_config.Pi0Config(
        pi05=True,
        action_horizon=10,
        discrete_state_input=False,
        train_spatial_augmentation=False,
        phase_moe=True,
    )


def auxiliary_scale(step: int, steps: int, warmup_steps: int) -> float:
    if step <= warmup_steps:
        return 0.0
    anneal_start = warmup_steps + int(0.7 * (steps - warmup_steps))
    if step <= anneal_start:
        return 1.0
    progress = (step - anneal_start) / max(steps - anneal_start, 1)
    return 1.0 - 0.9 * progress


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", choices=("oracle_train", "uniform_train"), required=True)
    parser.add_argument("--train-sidecar", required=True)
    parser.add_argument("--eval-sidecar-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--validation-sample-ids", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--train-batch-size", type=int, default=4)
    parser.add_argument("--validation-batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0 <= args.warmup_steps < args.steps:
        raise ValueError("warmup_steps must be in [0, steps)")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    validation_ids = args.validation_sample_ids.read_text(encoding="utf-8").splitlines()
    if not validation_ids or len(validation_ids) % args.validation_batch_size:
        raise ValueError("Validation sample IDs must be non-empty and batch aligned")

    config = model_config()
    params = _model.restore_params(args.checkpoint, dtype=jnp.bfloat16)
    model = config.load(params, allow_missing_optional_adapter_params=True)
    trainable_filter = nnx.All(nnx.Param, nnx.Not(config.get_freeze_filter()))
    trainable = nnx.state(model, trainable_filter)
    initial_sha = base.state_sha256(trainable)
    parameter_count = sum(variable.value.size for _, variable in trainable.flat_state().items())
    schedule = optax.warmup_cosine_decay_schedule(0.0, 1e-4, 100, max(args.steps, 101), 1e-5)
    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(schedule, b1=0.9, b2=0.95, eps=1e-8, weight_decay=1e-6),
    )
    opt_state = optimizer.init(trainable)

    @nnx.jit
    def train_step(candidate, optimizer_state, observation, actions, noise, flow_time, aux_scale):
        def loss_fn(current):
            losses, diagnostics = current.compute_loss_with_diagnostics(
                jax.random.key(54000),
                observation,
                actions,
                train=True,
                noise=noise,
                time=flow_time,
                phase_moe_aux_scale=aux_scale,
            )
            return jnp.mean(losses), diagnostics

        (loss, diagnostics), gradients = nnx.value_and_grad(
            loss_fn, argnums=nnx.DiffState(0, trainable_filter), has_aux=True
        )(candidate)
        grad_norm = optax.global_norm(gradients)
        current_params = nnx.state(candidate, trainable_filter)
        updates, optimizer_state = optimizer.update(gradients, optimizer_state, current_params)
        nnx.update(candidate, optax.apply_updates(current_params, updates))
        return loss, grad_norm, optimizer_state, diagnostics

    @nnx.jit
    def eval_step(candidate, observation, actions, noise, flow_time):
        losses, _ = candidate.compute_loss_with_diagnostics(
            jax.random.key(55000),
            observation,
            actions,
            train=False,
            noise=noise,
            time=flow_time,
            phase_moe_aux_scale=0.0,
        )
        return jnp.mean(losses, axis=-1)

    base.save_adapter(args.output_dir / "adapter_step_0000.npz", trainable)
    train_log = []
    sequence_digest = hashlib.sha256()
    loader = base.train_loader(config, args.train_sidecar, args.train_batch_size, args.steps, args.seed)
    start = time.perf_counter()
    for step, (observation, actions, metadata) in enumerate(loader.iter_with_metadata(), start=1):
        sequence_digest.update("\n".join(metadata.sample_ids).encode())
        scale = auxiliary_scale(step, args.steps, args.warmup_steps) if args.condition == "oracle_train" else 0.0
        if step <= args.warmup_steps or args.condition == "uniform_train":
            uniform = jnp.full_like(observation.por_phase_probabilities, 0.25)
            observation = observation.replace(por_phase_probabilities=uniform)
        noise = jax.random.normal(jax.random.fold_in(jax.random.key(56000 + step), args.seed), actions.shape)
        flow_time = jax.random.beta(
            jax.random.fold_in(jax.random.key(57000 + step), args.seed), 1.5, 1.0, (args.train_batch_size,)
        ) * 0.999 + 0.001
        step_start = time.perf_counter()
        loss, grad_norm, opt_state, diagnostics = train_step(
            model, opt_state, observation, actions, noise, flow_time, jnp.asarray(scale, dtype=jnp.float32)
        )
        jax.block_until_ready(loss)
        entry = {
            "step": step,
            "loss": float(loss),
            "gradient_norm": float(grad_norm),
            "learning_rate": float(schedule(step - 1)),
            "auxiliary_scale": scale,
            "flow_loss": float(diagnostics["phase_moe_flow_loss"]),
            "phase_loss": float(diagnostics["phase_moe_phase_loss"]),
            "route_loss": float(diagnostics["phase_moe_route_loss"]),
            "wall_seconds": time.perf_counter() - step_start,
        }
        train_log.append(entry)
        if step == 1 or step % 100 == 0:
            base.save_adapter(args.output_dir / f"adapter_step_{step:04d}.npz", nnx.state(model, trainable_filter))
            base.write_json(
                args.output_dir / "progress.json",
                {"condition": args.condition, "completed_step": step, "latest": entry},
            )
            print(
                f"[{args.condition}] step={step} loss={entry['loss']:.6f} "
                f"flow={entry['flow_loss']:.6f} aux={scale:.3f}",
                flush=True,
            )

    validation = {}
    validation_id_hashes = set()
    for eval_condition in ("uniform", "oracle", "predicted", "shuffled"):
        sidecar = args.eval_sidecar_root / f"sidecar_{eval_condition}"
        losses = []
        observed_ids = []
        loader = base.validation_loader(config, str(sidecar), validation_ids, args.validation_batch_size, args.seed)
        for batch_index, (observation, actions, metadata) in enumerate(loader.iter_with_metadata()):
            observed_ids.extend(metadata.sample_ids)
            noise = jax.random.normal(jax.random.fold_in(jax.random.key(58000), batch_index), actions.shape)
            flow_time = jnp.linspace(0.2, 0.9, args.validation_batch_size)
            values = eval_step(model, observation, actions, noise, flow_time)
            losses.append(np.asarray(jax.device_get(values), dtype=np.float32))
        if observed_ids != validation_ids:
            raise ValueError(f"Validation order differs for {eval_condition}")
        values = np.concatenate(losses)
        np.savez(args.output_dir / f"validation_{eval_condition}.npz", losses=values)
        validation[eval_condition] = {
            "mean": float(np.mean(values)),
            "finite": bool(np.isfinite(values).all()),
            "rows": int(values.size),
        }
        validation_id_hashes.add(hashlib.sha256("\n".join(observed_ids).encode()).hexdigest())

    final_state = nnx.state(model, trainable_filter)
    finite_log = all(
        np.isfinite(entry[name])
        for entry in train_log
        for name in ("loss", "gradient_norm", "learning_rate", "flow_loss", "phase_loss", "route_loss")
    )
    report = {
        "status": "PASS"
        if len(train_log) == args.steps
        and finite_log
        and all(item["finite"] for item in validation.values())
        and len(validation_id_hashes) == 1
        else "FAIL",
        "scope": "PHASE_MOE_SAME_CHECKPOINT_INTERVENTION_NO_OBJECT_NO_TEST_NO_ROLLOUT",
        "condition": args.condition,
        "seed": args.seed,
        "steps": args.steps,
        "warmup_steps": args.warmup_steps,
        "trainable_parameter_count": int(parameter_count),
        "initial_adapter_state_sha256": initial_sha,
        "final_adapter_state_sha256": base.state_sha256(final_state),
        "adapter_updated": initial_sha != base.state_sha256(final_state),
        "train_sample_sequence_sha256": sequence_digest.hexdigest(),
        "validation_sample_ids_sha256": next(iter(validation_id_hashes)),
        "validation": validation,
        "train_log": train_log,
        "training_wall_seconds": time.perf_counter() - start,
        "test_rows_read": 0,
        "rollouts_run": 0,
    }
    base.write_json(args.output_dir / "report.json", report)
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
