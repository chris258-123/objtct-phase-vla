"""Train and audit the low-disturbance Phase-token adapter."""

from __future__ import annotations

import argparse
import dataclasses
import functools
import hashlib
import json
from pathlib import Path
import time

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import torch
from train import train_step

from openpi.training import config as _config
from openpi.training import data_loader as _data_loader
from openpi.training import evidence as _evidence
from openpi.training import sharding
from openpi.training import train_state as _train_state
from openpi.training.libero_plus import LiberoPlusDataset


def save_adapter(path: Path, params: nnx.State, trainable_filter) -> None:
    arrays = {
        "/".join(str(part) for part in key): np.asarray(jax.device_get(variable.value))
        for key, variable in params.filter(trainable_filter).flat_state().items()
    }
    np.savez(path, **arrays)


def with_sidecar(config, sidecar: str):
    return dataclasses.replace(
        config,
        data=dataclasses.replace(config.data, phase_only_sidecar_path=sidecar),
    )


def validation_loader(config, sidecar: str, sample_ids: list[str]):
    factory = dataclasses.replace(
        config.data,
        phase_only_sidecar_path=sidecar,
        phase_only_split="validation",
    )
    data_config = factory.create(Path("/tmp/phase_token_validation_assets"), config.model)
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
        raise ValueError(f"Validation sidecar is missing {len(missing)} frozen sample IDs")
    subset = torch.utils.data.Subset(dataset, [index_by_id[sample_id] for sample_id in sample_ids])
    return _data_loader.create_torch_data_loader(
        data_config,
        config.model,
        action_horizon=config.model.action_horizon,
        batch_size=config.batch_size,
        shuffle=False,
        num_batches=len(sample_ids) // config.batch_size,
        num_workers=config.num_workers,
        seed=config.seed,
        dataset=subset,
    )


def bootstrap_ci(values: np.ndarray, *, seed: int, draws: int = 5_000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = np.empty(draws, dtype=np.float64)
    for draw in range(draws):
        means[draw] = np.mean(values[rng.integers(0, len(values), size=len(values))])
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def evaluate(
    model,
    config,
    sidecar: str,
    sample_ids: list[str],
    *,
    force_uniform: bool = False,
) -> np.ndarray:
    @nnx.jit
    def eval_step(candidate, observation, actions, noise, flow_time):
        if force_uniform:
            observation = observation.replace(
                por_phase_probabilities=jnp.full_like(observation.por_phase_probabilities, 0.25)
            )
        return jnp.mean(
            candidate.compute_loss_with_diagnostics(
                jax.random.key(81000), observation, actions, train=False, noise=noise, time=flow_time
            )[0],
            axis=-1,
        )

    losses = []
    observed_ids = []
    loader = validation_loader(config, sidecar, sample_ids)
    for batch_index, (observation, actions, metadata) in enumerate(loader.iter_with_metadata()):
        observed_ids.extend(metadata.sample_ids)
        noise = jax.random.normal(jax.random.fold_in(jax.random.key(82000), batch_index), actions.shape)
        flow_time = jnp.linspace(0.2, 0.9, config.batch_size)
        losses.append(np.asarray(jax.device_get(eval_step(model, observation, actions, noise, flow_time))))
    if observed_ids != sample_ids:
        raise ValueError("Validation loader order differs from the frozen sample list")
    return np.concatenate(losses).astype(np.float64)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--validation-ids", type=Path, required=True)
    parser.add_argument("--oracle-sidecar", required=True)
    parser.add_argument("--predicted-sidecar", required=True)
    parser.add_argument("--shuffled-sidecar", required=True)
    parser.add_argument("--steps", type=int, default=5_000)
    parser.add_argument(
        "--curriculum",
        choices=("frontloaded_v1", "staged_mix_v2"),
        default="frontloaded_v1",
    )
    args = parser.parse_args()
    if args.steps <= 0 or args.steps > 5_000:
        raise ValueError("steps must be in [1, 5000]")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    validation_ids = args.validation_ids.read_text(encoding="utf-8").splitlines()
    if len(validation_ids) != 2_048 or len(validation_ids) != len(set(validation_ids)):
        raise ValueError("Expected 2048 unique frozen validation IDs")

    config = _config.get_config("phase_token_pi05_libero_matched_flow")
    if config.num_train_steps != 5_000 or config.batch_size != 8 or config.ema_decay != 0.999:
        raise ValueError("Phase-token run must retain the formal schedule, batch size, and EMA")
    if str(config.data.phase_only_sidecar_path) != args.predicted_sidecar:
        raise ValueError("Training config and requested predicted sidecar differ")

    oracle_steps = min(max(args.steps // 5, 1), 1_000)
    if args.curriculum == "frontloaded_v1":
        mixed_steps = 0
        final_predicted_steps = args.steps - oracle_steps
        schedule = [("oracle", "oracle")] * oracle_steps + [
            ("predicted", "predicted")
        ] * final_predicted_steps
    else:
        mixed_steps = args.steps // 2
        final_predicted_steps = args.steps - oracle_steps - mixed_steps
        mixed_schedule = [
            ("oracle", "mixed_oracle") if index % 10 < 7 else ("predicted", "mixed_predicted")
            for index in range(mixed_steps)
        ]
        schedule = (
            [("oracle", "oracle")] * oracle_steps
            + mixed_schedule
            + [("predicted", "predicted")] * final_predicted_steps
        )
    oracle_batches = sum(source == "oracle" for source, _ in schedule)
    predicted_batches = len(schedule) - oracle_batches
    mesh = sharding.make_mesh(config.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    oracle_loader = _data_loader.create_data_loader(
        with_sidecar(config, args.oracle_sidecar),
        sharding=data_sharding,
        shuffle=True,
        num_batches=oracle_batches,
    )
    predicted_loader = None
    if predicted_batches:
        predicted_loader = _data_loader.create_data_loader(
            config,
            sharding=data_sharding,
            shuffle=True,
            num_batches=predicted_batches,
        )

    train_rng, init_rng = jax.random.split(jax.random.key(config.seed))
    state, state_sharding = _train_state.init_train_state(config, init_rng, mesh, resume=False)
    jax.block_until_ready(state)
    initial_trainable = _evidence.fingerprint_trainable_params(state.params, config.trainable_filter)
    initial_frozen = _evidence.fingerprint_frozen_params(state.params, config.freeze_filter)
    initial_ema_frozen = _evidence.fingerprint_frozen_params(state.ema_params, config.freeze_filter)
    save_adapter(args.output_dir / "adapter_raw_step_0000.npz", state.params, config.trainable_filter)

    compiled_step = jax.jit(
        functools.partial(train_step, config),
        in_shardings=(replicated_sharding, state_sharding, data_sharding),
        out_shardings=(state_sharding, replicated_sharding),
        donate_argnums=(1,),
    )
    train_metrics = []
    sample_digest = hashlib.sha256()
    max_residual = 0.0
    started = time.perf_counter()
    source_iterators = {"oracle": iter(oracle_loader.iter_with_metadata())}
    if predicted_loader is not None:
        source_iterators["predicted"] = iter(predicted_loader.iter_with_metadata())
    step_index = 0
    for source, curriculum_stage in schedule:
        observation, actions, metadata = next(source_iterators[source])
        step_index += 1
        sample_digest.update((curriculum_stage + "\n" + "\n".join(metadata.sample_ids) + "\n").encode())
        with sharding.set_mesh(mesh):
            state, info = compiled_step(train_rng, state, (observation, actions))
        scalar_metrics = _evidence.finite_scalar_metrics(info)
        max_residual = max(max_residual, scalar_metrics["phase_token_residual_max_abs"])
        stage_boundary = step_index in (oracle_steps, oracle_steps + mixed_steps)
        if step_index == 1 or step_index % 100 == 0 or stage_boundary:
            record = {"step": step_index, "curriculum_stage": curriculum_stage, **scalar_metrics}
            train_metrics.append(record)
            print(
                f"step={step_index} stage={curriculum_stage} loss={scalar_metrics['loss']:.6f} "
                f"grad={scalar_metrics['grad_norm']:.6f} "
                f"residual_rms={scalar_metrics['phase_token_residual_rms']:.6f}",
                flush=True,
            )
            args.output_dir.joinpath("progress.json").write_text(
                json.dumps({"completed_step": step_index, "latest": record}, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )

    if step_index != args.steps:
        raise ValueError(f"Training produced {step_index} steps, expected {args.steps}")
    jax.block_until_ready(state)
    final_trainable = _evidence.fingerprint_trainable_params(state.params, config.trainable_filter)
    final_frozen = _evidence.fingerprint_frozen_params(state.params, config.freeze_filter)
    final_ema_trainable = _evidence.fingerprint_trainable_params(state.ema_params, config.trainable_filter)
    final_ema_frozen = _evidence.fingerprint_frozen_params(state.ema_params, config.freeze_filter)
    save_adapter(args.output_dir / f"adapter_raw_step_{args.steps:04d}.npz", state.params, config.trainable_filter)
    save_adapter(args.output_dir / f"adapter_ema_step_{args.steps:04d}.npz", state.ema_params, config.trainable_filter)

    eval_model = nnx.merge(state.model_def, state.ema_params)
    eval_model.eval()
    eval_model.phase_token_consistency_weight = 0.0
    oracle = evaluate(eval_model, config, args.oracle_sidecar, validation_ids)
    predicted = evaluate(eval_model, config, args.predicted_sidecar, validation_ids)
    shuffled = evaluate(eval_model, config, args.shuffled_sidecar, validation_ids)
    uniform = evaluate(eval_model, config, args.predicted_sidecar, validation_ids, force_uniform=True)

    assert eval_model.phase_token_adapter is not None
    eval_model.phase_token_adapter.up_kernel.value = jnp.zeros_like(
        eval_model.phase_token_adapter.up_kernel.value
    )
    bypass = evaluate(eval_model, config, args.predicted_sidecar, validation_ids)

    pred_shuffle = predicted - shuffled
    pred_bypass = predicted - bypass
    oracle_pred = oracle - predicted
    pred_shuffle_ci = bootstrap_ci(pred_shuffle, seed=83001)
    pred_bypass_ci = bootstrap_ci(pred_bypass, seed=83002)
    oracle_pred_ci = bootstrap_ci(oracle_pred, seed=83003)
    uniform_bypass_max = float(np.max(np.abs(uniform - bypass)))
    gates = {
        "completed_all_steps": int(state.step) == args.steps,
        "adapter_updated": initial_trainable["sha256"] != final_trainable["sha256"],
        "ema_adapter_updated": initial_trainable["sha256"] != final_ema_trainable["sha256"],
        "frozen_parameters_unchanged": initial_frozen == final_frozen,
        "frozen_ema_parameters_unchanged": initial_ema_frozen == final_ema_frozen,
        "all_validation_losses_finite": bool(
            all(np.isfinite(values).all() for values in (oracle, predicted, shuffled, uniform, bypass))
        ),
        "uniform_is_exact_bypass": uniform_bypass_max == 0.0,
        "predicted_beats_shuffled_95ci": pred_shuffle_ci[1] < 0.0,
        "predicted_not_worse_than_bypass_95ci": pred_bypass_ci[1] <= 0.0,
        "oracle_not_worse_than_predicted_mean": float(np.mean(oracle_pred)) <= 0.0,
        "residual_cap_respected": max_residual <= config.model.phase_token_residual_cap + 1e-6,
    }
    report = {
        "status": "PASS" if all(gates.values()) else "FAIL",
        "scope": "PHASE_TOKEN_CURRICULUM_PAIRED_OFFLINE_GATE_NO_ROLLOUT",
        "config": config.name,
        "curriculum": args.curriculum,
        "steps": args.steps,
        "oracle_curriculum_steps": oracle_steps,
        "mixed_curriculum_steps": mixed_steps,
        "mixed_oracle_steps": sum(stage == "mixed_oracle" for _, stage in schedule),
        "mixed_predicted_steps": sum(stage == "mixed_predicted" for _, stage in schedule),
        "final_predicted_curriculum_steps": final_predicted_steps,
        "total_oracle_batches": oracle_batches,
        "total_predicted_batches": predicted_batches,
        "batch_size": config.batch_size,
        "seed": config.seed,
        "gates": gates,
        "initial_trainable": initial_trainable,
        "final_trainable": final_trainable,
        "final_ema_trainable": final_ema_trainable,
        "initial_frozen": initial_frozen,
        "final_frozen": final_frozen,
        "initial_ema_frozen": initial_ema_frozen,
        "final_ema_frozen": final_ema_frozen,
        "validation_rows": len(validation_ids),
        "validation_ids_sha256": hashlib.sha256(("\n".join(validation_ids) + "\n").encode()).hexdigest(),
        "train_sample_sequence_sha256": sample_digest.hexdigest(),
        "oracle_flow_mse_mean": float(np.mean(oracle)),
        "predicted_flow_mse_mean": float(np.mean(predicted)),
        "shuffled_flow_mse_mean": float(np.mean(shuffled)),
        "uniform_flow_mse_mean": float(np.mean(uniform)),
        "bypass_flow_mse_mean": float(np.mean(bypass)),
        "predicted_minus_shuffled_mean": float(np.mean(pred_shuffle)),
        "predicted_minus_shuffled_bootstrap_95ci": list(pred_shuffle_ci),
        "predicted_minus_bypass_mean": float(np.mean(pred_bypass)),
        "predicted_minus_bypass_bootstrap_95ci": list(pred_bypass_ci),
        "oracle_minus_predicted_mean": float(np.mean(oracle_pred)),
        "oracle_minus_predicted_bootstrap_95ci": list(oracle_pred_ci),
        "uniform_minus_bypass_max_abs": uniform_bypass_max,
        "max_training_residual_abs": max_residual,
        "train_metrics": train_metrics,
        "wall_seconds": time.perf_counter() - started,
        "test_rows_read": 0,
        "rollouts_run": 0,
    }
    np.savez(
        args.output_dir / "validation_losses.npz",
        oracle=oracle.astype(np.float32),
        predicted=predicted.astype(np.float32),
        shuffled=shuffled.astype(np.float32),
        uniform=uniform.astype(np.float32),
        bypass=bypass.astype(np.float32),
    )
    args.output_dir.joinpath("report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
