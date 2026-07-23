"""Run one frozen Stage 3B POR pilot condition."""

from __future__ import annotations

import argparse
import collections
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

from dry_run_por_stage3b import sanitize
from dry_run_por_stage3b import restore_adapter
from dry_run_por_stage3b import save_adapter
from dry_run_por_stage3b import sha256_file
from dry_run_por_stage3b import state_sha256
from openpi.models import model as _model
from openpi.models import pi0_config
from openpi.models import por as por_lib
from openpi.training import config as _config
from openpi.training import data_loader as _data_loader
from openpi.training.libero_plus import LiberoPlusDataset


def write_json_atomic(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def data_factory(sidecar: str, split: str) -> _config.LiberoPlusDataConfig:
    return _config.LiberoPlusDataConfig(
        assets=_config.AssetsConfig(
            assets_dir="/root/autodl-tmp/slotvla_project/checkpoints/pi05_libero/assets",
            asset_id="physical-intelligence/libero",
        ),
        split=None,
        por_sidecar_path=sidecar,
        por_split=split,
        por_inputs_only=True,
    )


def train_loader(model_config, sidecar: str, *, batch_size: int, steps: int, seed: int):
    config = _config.TrainConfig(
        name="por_stage3b_pilot",
        exp_name="pilot",
        model=model_config,
        data=data_factory(sidecar, "train"),
        batch_size=batch_size,
        num_workers=2,
        seed=seed,
        freeze_filter=model_config.get_freeze_filter(),
        wandb_enabled=False,
    )
    return _data_loader.create_data_loader(config, shuffle=True, num_batches=steps)


def validation_loader(model_config, sidecar: str, sample_ids: list[str], *, batch_size: int, seed: int = 17):
    factory = data_factory(sidecar, "validation")
    data_config = factory.create(Path("/tmp/unused_por_assets"), model_config)
    dataset = LiberoPlusDataset(
        data_config.libero_plus_index,
        max_objects=data_config.libero_plus_max_objects,
        por_sidecar=data_config.libero_plus_por_sidecar,
        por_split="validation",
        por_inputs_only=True,
    )
    index_by_id = {
        f"{entry.suite}/{entry.task}/{entry.demo}/{entry.frame}": index
        for index, entry in enumerate(dataset.entries)
    }
    missing = [sample_id for sample_id in sample_ids if sample_id not in index_by_id]
    if missing:
        raise ValueError(f"Validation subset has {len(missing)} IDs absent from condition dataset")
    subset = torch.utils.data.Subset(dataset, [index_by_id[sample_id] for sample_id in sample_ids])
    return _data_loader.create_torch_data_loader(
        data_config,
        model_config,
        action_horizon=model_config.action_horizon,
        batch_size=batch_size,
        shuffle=False,
        num_batches=len(sample_ids) // batch_size,
        num_workers=2,
        seed=seed,
        dataset=subset,
    )


def episode_macro(sample_ids: list[str], losses: np.ndarray) -> float:
    by_episode: dict[str, list[float]] = collections.defaultdict(list)
    for sample_id, loss in zip(sample_ids, losses, strict=True):
        by_episode[sample_id.rsplit("/", 1)[0]].append(float(loss))
    return float(np.mean([np.mean(values) for values in by_episode.values()]))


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
    parser.add_argument("--evaluation-interval", type=int, default=250)
    parser.add_argument("--checkpoint-interval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    validation_ids = args.validation_sample_ids.read_text(encoding="utf-8").splitlines()
    if len(validation_ids) != 2048 or len(validation_ids) != len(set(validation_ids)):
        raise ValueError("Stage 3B validation subset must contain 2,048 unique sample IDs")
    model_config = pi0_config.Pi0Config(
        pi05=True,
        action_horizon=10,
        discrete_state_input=False,
        train_spatial_augmentation=False,
        por=True,
    )
    print(f"[{args.condition}] restoring official pi0.5", flush=True)
    base_params = _model.restore_params(args.checkpoint, dtype=jnp.bfloat16)
    model = model_config.load(base_params, allow_missing_optional_adapter_params=True)
    model.por_adapter = por_lib.PorAdapter(
        2048,
        visual_dim=model_config.por_visual_dim,
        geometry_dim=model_config.por_geometry_dim,
        phase_dim=model_config.por_phase_dim,
        attention_dim=model_config.por_attention_dim,
        rngs=nnx.Rngs(args.seed),
    )
    trainable_filter = nnx.All(nnx.Param, nnx.Not(model_config.get_freeze_filter()))
    trainable = nnx.state(model, trainable_filter)
    initial_adapter_state_sha256 = state_sha256(trainable)
    trainable_parameter_count = sum(variable.value.size for _, variable in trainable.flat_state().items())
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=1e-4,
        warmup_steps=100,
        decay_steps=args.steps,
        end_value=1e-5,
    )
    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(schedule, b1=0.9, b2=0.95, eps=1e-8, weight_decay=1e-6),
    )
    opt_state = optimizer.init(trainable)

    @nnx.jit
    def train_step(model, opt_state, observation, actions, noise, flow_time):
        def loss_fn(candidate):
            loss, _ = candidate.compute_loss_with_diagnostics(
                jax.random.key(44000),
                observation,
                actions,
                train=True,
                noise=noise,
                time=flow_time,
            )
            return jnp.mean(loss)

        loss, gradients = nnx.value_and_grad(
            loss_fn,
            argnums=nnx.DiffState(0, trainable_filter),
        )(model)
        grad_norm = optax.global_norm(gradients)
        params = nnx.state(model, trainable_filter)
        updates, opt_state = optimizer.update(gradients, opt_state, params)
        nnx.update(model, optax.apply_updates(params, updates))
        return loss, grad_norm, opt_state

    @nnx.jit
    def validation_loss(model, observation, actions, noise, flow_time):
        losses, _ = model.compute_loss_with_diagnostics(
            jax.random.key(45000),
            observation,
            actions,
            train=False,
            noise=noise,
            time=flow_time,
        )
        return jnp.mean(losses, axis=-1)

    def evaluate(step: int) -> dict:
        print(f"[{args.condition}] validation step={step}", flush=True)
        draw_losses = [[], []]
        observed_ids = []
        loader = validation_loader(
            model_config,
            args.sidecar,
            validation_ids,
            batch_size=args.validation_batch_size,
            seed=args.seed,
        )
        for batch_index, (raw_observation, actions, metadata) in enumerate(loader.iter_with_metadata()):
            observation = sanitize(raw_observation)
            observed_ids.extend(metadata.sample_ids)
            for draw, offset in enumerate((31000, 32000)):
                draw_key = jax.random.fold_in(jax.random.key(offset), args.seed)
                noise = jax.random.normal(jax.random.fold_in(draw_key, batch_index), actions.shape)
                start_time = 0.15 + 0.10 * draw
                flow_time = jnp.linspace(start_time, start_time + 0.70, args.validation_batch_size)
                values = validation_loss(model, observation, actions, noise, flow_time)
                draw_losses[draw].append(np.asarray(jax.device_get(values), dtype=np.float64))
        if observed_ids != validation_ids:
            raise ValueError("Validation loader order differs from frozen sample-ID manifest")
        by_draw = np.stack([np.concatenate(values) for values in draw_losses], axis=0)
        losses = np.mean(by_draw, axis=0)
        artifact_path = args.output_dir / f"validation_step_{step:04d}.npz"
        np.savez(
            artifact_path,
            losses=losses.astype(np.float32),
            draw_losses=by_draw.astype(np.float32),
        )
        return {
            "step": step,
            "episode_macro_flow_mse": episode_macro(validation_ids, losses),
            "window_mean_flow_mse": float(np.mean(losses)),
            "artifact": artifact_path.name,
            "artifact_sha256": sha256_file(artifact_path),
        }

    checkpoints = []
    evaluations = []
    step0_path = args.output_dir / "adapter_step_0000.npz"
    save_adapter(step0_path, nnx.state(model, trainable_filter))
    restore_adapter(model, step0_path, trainable_filter)
    step0_strict_reload = state_sha256(nnx.state(model, trainable_filter)) == initial_adapter_state_sha256
    if not step0_strict_reload:
        raise ValueError("Step-0 adapter differs after strict checkpoint reload")
    checkpoints.append({"step": 0, "path": step0_path.name, "sha256": sha256_file(step0_path)})
    evaluations.append(evaluate(0))

    sample_sequence_digest = hashlib.sha256()
    train_log = []
    loader = train_loader(
        model_config,
        args.sidecar,
        batch_size=args.train_batch_size,
        steps=args.steps,
        seed=args.seed,
    )
    start_training = time.perf_counter()
    for step, (raw_observation, actions, metadata) in enumerate(loader.iter_with_metadata(), start=1):
        observation = sanitize(raw_observation)
        sample_sequence_digest.update("\n".join(metadata.sample_ids).encode())
        noise_key = jax.random.fold_in(jax.random.key(46000 + step), args.seed)
        time_key = jax.random.fold_in(jax.random.key(47000 + step), args.seed)
        noise = jax.random.normal(noise_key, actions.shape)
        flow_time = jax.random.beta(time_key, 1.5, 1.0, (args.train_batch_size,))
        flow_time = flow_time * 0.999 + 0.001
        start = time.perf_counter()
        loss, grad_norm, opt_state = train_step(model, opt_state, observation, actions, noise, flow_time)
        jax.block_until_ready(loss)
        entry = {
            "step": step,
            "loss": float(loss),
            "gradient_norm": float(grad_norm),
            "learning_rate": float(schedule(step - 1)),
            "wall_seconds": time.perf_counter() - start,
        }
        train_log.append(entry)
        if step == 1 or step % 50 == 0:
            print(
                f"[{args.condition}] step={step} loss={entry['loss']:.6f} grad={entry['gradient_norm']:.6f}",
                flush=True,
            )
        if step % args.checkpoint_interval == 0:
            path = args.output_dir / f"adapter_step_{step:04d}.npz"
            save_adapter(path, nnx.state(model, trainable_filter))
            checkpoints.append({"step": step, "path": path.name, "sha256": sha256_file(path)})
        if step % args.evaluation_interval == 0:
            evaluations.append(evaluate(step))
            progress = {
                "condition": args.condition,
                "completed_step": step,
                "latest_train": entry,
                "evaluations": evaluations,
            }
            write_json_atomic(args.output_dir / "progress.json", progress)

    finite_train = all(
        np.isfinite(entry[name])
        for entry in train_log
        for name in ("loss", "gradient_norm", "learning_rate", "wall_seconds")
    )
    best = min(evaluations, key=lambda result: result["episode_macro_flow_mse"])
    memory_stats = jax.devices()[0].memory_stats() or {}
    report = {
        "status": "PASS" if finite_train and len(train_log) == args.steps else "FAIL",
        "scope": "STAGE3B_SINGLE_SEED_VALIDATION_PILOT_NO_TEST_NO_ROLLOUT",
        "condition": args.condition,
        "seed": args.seed,
        "steps": args.steps,
        "train_batch_size": args.train_batch_size,
        "validation_batch_size": args.validation_batch_size,
        "trainable_parameter_count": int(trainable_parameter_count),
        "initial_adapter_state_sha256": initial_adapter_state_sha256,
        "step0_strict_reload": step0_strict_reload,
        "sample_sequence_sha256": sample_sequence_digest.hexdigest(),
        "validation_sample_ids_sha256": hashlib.sha256("\n".join(validation_ids).encode()).hexdigest(),
        "train_log": train_log,
        "checkpoints": checkpoints,
        "evaluations": evaluations,
        "selected": best,
        "finite_train": finite_train,
        "training_wall_seconds": time.perf_counter() - start_training,
        "peak_bytes_in_use": int(memory_stats.get("peak_bytes_in_use", 0)),
        "script_sha256": sha256_file(Path(__file__)),
        "test_rows_read": 0,
        "rollouts_run": 0,
    }
    write_json_atomic(args.output_dir / "report.json", report)
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
