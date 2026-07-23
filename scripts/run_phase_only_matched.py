"""Train one frozen-pi0.5 Phase-only action-control condition."""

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
import torch

from openpi.models import model as _model
from openpi.models import pi0_config
from openpi.training import config as _config
from openpi.training import data_loader as _data_loader
from openpi.training.libero_plus import LiberoPlusDataset


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def state_sha256(state: nnx.State) -> str:
    digest = hashlib.sha256()
    for path, variable in sorted(state.flat_state().items()):
        name = "/".join(str(part) for part in path)
        values = np.asarray(jax.device_get(variable.value))
        digest.update(name.encode())
        digest.update(str(values.shape).encode())
        digest.update(str(values.dtype).encode())
        digest.update(values.tobytes())
    return digest.hexdigest()


def save_adapter(path: Path, state: nnx.State) -> None:
    arrays = {
        "/".join(str(part) for part in key): np.asarray(jax.device_get(value.value))
        for key, value in state.flat_state().items()
    }
    np.savez(path, **arrays)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def data_factory(sidecar: str, split: str) -> _config.LiberoPlusDataConfig:
    return _config.LiberoPlusDataConfig(
        assets=_config.AssetsConfig(
            assets_dir="/root/autodl-tmp/slotvla_project/checkpoints/pi05_libero/assets",
            asset_id="physical-intelligence/libero",
        ),
        split=None,
        phase_only_sidecar_path=sidecar,
        phase_only_split=split,
        phase_only_inputs_only=True,
    )


def model_config() -> pi0_config.Pi0Config:
    return pi0_config.Pi0Config(
        pi05=True,
        action_horizon=10,
        discrete_state_input=False,
        train_spatial_augmentation=False,
        phase_only=True,
    )


def train_loader(config, sidecar: str, batch_size: int, steps: int, seed: int):
    train_config = _config.TrainConfig(
        name="phase_only_matched",
        exp_name="phase_only",
        model=config,
        data=data_factory(sidecar, "train"),
        batch_size=batch_size,
        num_workers=2,
        seed=seed,
        freeze_filter=config.get_freeze_filter(),
        wandb_enabled=False,
    )
    return _data_loader.create_data_loader(train_config, shuffle=True, num_batches=steps)


def validation_loader(config, sidecar: str, sample_ids: list[str], batch_size: int, seed: int):
    data_config = data_factory(sidecar, "validation").create(Path("/tmp/unused_phase_only_assets"), config)
    dataset = LiberoPlusDataset(
        data_config.libero_plus_index,
        max_objects=data_config.libero_plus_max_objects,
        phase_only_sidecar=data_config.libero_plus_phase_only_sidecar,
        phase_only_split="validation",
        phase_only_inputs_only=True,
    )
    index_by_id = {
        f"{entry.suite}/{entry.task}/{entry.demo}/{entry.frame}": index
        for index, entry in enumerate(dataset.entries)
    }
    missing = [sample_id for sample_id in sample_ids if sample_id not in index_by_id]
    if missing:
        raise ValueError(f"Validation sample IDs missing from Phase-only dataset: {len(missing)}")
    subset = torch.utils.data.Subset(dataset, [index_by_id[sample_id] for sample_id in sample_ids])
    return _data_loader.create_torch_data_loader(
        data_config,
        config,
        action_horizon=config.action_horizon,
        batch_size=batch_size,
        shuffle=False,
        num_batches=len(sample_ids) // batch_size,
        num_workers=2,
        seed=seed,
        dataset=subset,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", required=True)
    parser.add_argument("--sidecar", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--validation-sample-ids", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--train-batch-size", type=int, default=4)
    parser.add_argument("--validation-batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    validation_ids = args.validation_sample_ids.read_text(encoding="utf-8").splitlines()
    if not validation_ids or len(validation_ids) % args.validation_batch_size:
        raise ValueError("Validation sample IDs must be non-empty and batch aligned")

    config = model_config()
    print(f"[{args.condition}] restoring official pi0.5", flush=True)
    base_params = _model.restore_params(args.checkpoint, dtype=jnp.bfloat16)
    model = config.load(base_params, allow_missing_optional_adapter_params=True)
    trainable_filter = nnx.All(nnx.Param, nnx.Not(config.get_freeze_filter()))
    trainable = nnx.state(model, trainable_filter)
    initial_sha = state_sha256(trainable)
    parameter_count = sum(variable.value.size for _, variable in trainable.flat_state().items())
    schedule = optax.warmup_cosine_decay_schedule(0.0, 1e-4, 100, max(args.steps, 101), 1e-5)
    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(schedule, b1=0.9, b2=0.95, eps=1e-8, weight_decay=1e-6),
    )
    opt_state = optimizer.init(trainable)

    @nnx.jit
    def train_step(candidate, optimizer_state, observation, actions, noise, flow_time):
        def loss_fn(current):
            return jnp.mean(
                current.compute_loss_with_diagnostics(
                    jax.random.key(44000), observation, actions, train=True, noise=noise, time=flow_time
                )[0]
            )

        loss, gradients = nnx.value_and_grad(loss_fn, argnums=nnx.DiffState(0, trainable_filter))(candidate)
        grad_norm = optax.global_norm(gradients)
        params = nnx.state(candidate, trainable_filter)
        updates, optimizer_state = optimizer.update(gradients, optimizer_state, params)
        nnx.update(candidate, optax.apply_updates(params, updates))
        return loss, grad_norm, optimizer_state

    @nnx.jit
    def eval_step(candidate, observation, actions, noise, flow_time):
        return jnp.mean(
            candidate.compute_loss_with_diagnostics(
                jax.random.key(45000), observation, actions, train=False, noise=noise, time=flow_time
            )[0],
            axis=-1,
        )

    step0 = args.output_dir / "adapter_step_0000.npz"
    save_adapter(step0, trainable)
    train_log = []
    sequence_digest = hashlib.sha256()
    loader = train_loader(config, args.sidecar, args.train_batch_size, args.steps, args.seed)
    start = time.perf_counter()
    for step, (observation, actions, metadata) in enumerate(loader.iter_with_metadata(), start=1):
        sequence_digest.update("\n".join(metadata.sample_ids).encode())
        noise = jax.random.normal(jax.random.fold_in(jax.random.key(46000 + step), args.seed), actions.shape)
        flow_time = jax.random.beta(
            jax.random.fold_in(jax.random.key(47000 + step), args.seed), 1.5, 1.0, (args.train_batch_size,)
        ) * 0.999 + 0.001
        step_start = time.perf_counter()
        loss, grad_norm, opt_state = train_step(model, opt_state, observation, actions, noise, flow_time)
        jax.block_until_ready(loss)
        entry = {
            "step": step,
            "loss": float(loss),
            "gradient_norm": float(grad_norm),
            "learning_rate": float(schedule(step - 1)),
            "wall_seconds": time.perf_counter() - step_start,
        }
        train_log.append(entry)
        if step == 1 or step % 100 == 0:
            save_adapter(args.output_dir / f"adapter_step_{step:04d}.npz", nnx.state(model, trainable_filter))
            write_json(args.output_dir / "progress.json", {"condition": args.condition, "completed_step": step, "latest": entry})
            print(f"[{args.condition}] step={step} loss={entry['loss']:.6f} grad={entry['gradient_norm']:.6f}", flush=True)

    validation_losses = []
    observed_ids = []
    validation = validation_loader(config, args.sidecar, validation_ids, args.validation_batch_size, args.seed)
    for batch_index, (observation, actions, metadata) in enumerate(validation.iter_with_metadata()):
        observed_ids.extend(metadata.sample_ids)
        noise = jax.random.normal(jax.random.fold_in(jax.random.key(48000), batch_index), actions.shape)
        flow_time = jnp.linspace(0.2, 0.9, args.validation_batch_size)
        values = eval_step(model, observation, actions, noise, flow_time)
        validation_losses.append(np.asarray(jax.device_get(values), dtype=np.float32))
    if observed_ids != validation_ids:
        raise ValueError("Validation loader order differs from frozen sample IDs")
    validation_losses = np.concatenate(validation_losses)
    final_state = nnx.state(model, trainable_filter)
    report = {
        "status": "PASS" if len(train_log) == args.steps and all(np.isfinite(x[name]) for x in train_log for name in ("loss", "gradient_norm", "learning_rate", "wall_seconds")) else "FAIL",
        "scope": "PHASE_ONLY_MATCHED_ACTION_TRAINING_NO_OBJECT_NO_ROLLOUT",
        "condition": args.condition,
        "seed": args.seed,
        "steps": args.steps,
        "train_batch_size": args.train_batch_size,
        "validation_rows": len(validation_ids),
        "trainable_parameter_count": int(parameter_count),
        "initial_adapter_state_sha256": initial_sha,
        "final_adapter_state_sha256": state_sha256(final_state),
        "adapter_updated": initial_sha != state_sha256(final_state),
        "train_sample_sequence_sha256": sequence_digest.hexdigest(),
        "validation_sample_ids_sha256": hashlib.sha256("\n".join(validation_ids).encode()).hexdigest(),
        "validation_flow_mse_mean": float(np.mean(validation_losses)),
        "validation_flow_mse_finite": bool(np.isfinite(validation_losses).all()),
        "train_log": train_log,
        "training_wall_seconds": time.perf_counter() - start,
        "test_rows_read": 0,
        "rollouts_run": 0,
    }
    write_json(args.output_dir / "report.json", report)
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
