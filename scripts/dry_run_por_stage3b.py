"""Two-step matched training dry-run for Stage 3B POR controls."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import time

from flax import traverse_util
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from openpi.models import model as _model
from openpi.models import pi0_config
from openpi.training import config as _config
from openpi.training import data_loader as _data_loader


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(4 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def sanitize(observation: _model.Observation) -> _model.Observation:
    return observation.replace(
        object_boxes=None,
        object_masks=None,
        object_ids=None,
        object_relevance=None,
        object_mask_valid=None,
        segmentations=None,
        segmentation_history=None,
        image_history=None,
        structural_domain_valid=None,
    )


def state_arrays(state: nnx.State) -> dict[str, np.ndarray]:
    return {
        "/".join(str(part) for part in path): np.asarray(jax.device_get(variable.value))
        for path, variable in state.flat_state().items()
    }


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


def save_adapter(path: Path, state: nnx.State) -> dict[str, list | str]:
    arrays = state_arrays(state)
    np.savez(path, **arrays)
    return {name: [list(values.shape), str(values.dtype)] for name, values in sorted(arrays.items())}


def restore_adapter(model: nnx.Module, path: Path, trainable_filter) -> dict[str, list | str]:
    target = nnx.state(model, trainable_filter)
    target_flat = {
        "/".join(str(part) for part in state_path): variable.value
        for state_path, variable in target.flat_state().items()
    }
    with np.load(path, allow_pickle=False) as saved:
        saved_contract = {name: [list(saved[name].shape), str(saved[name].dtype)] for name in sorted(saved.files)}
        target_contract = {name: [list(value.shape), str(value.dtype)] for name, value in sorted(target_flat.items())}
        if saved_contract != target_contract:
            raise ValueError("Adapter checkpoint does not strictly match the target parameter tree")
        pure = traverse_util.unflatten_dict({tuple(name.split("/")): jnp.asarray(saved[name]) for name in saved.files})
    target.replace_by_pure_dict(pure)
    nnx.update(model, target)
    return saved_contract


def make_loader(model_config, sidecar: str, *, batch_size: int):
    data = _config.LiberoPlusDataConfig(
        assets=_config.AssetsConfig(
            assets_dir="/root/autodl-tmp/slotvla_project/checkpoints/pi05_libero/assets",
            asset_id="physical-intelligence/libero",
        ),
        split=None,
        por_sidecar_path=sidecar,
        por_split="train",
        por_inputs_only=True,
    )
    config = _config.TrainConfig(
        name="por_stage3b_dry_run",
        exp_name="two_step",
        model=model_config,
        data=data,
        batch_size=batch_size,
        num_workers=0,
        freeze_filter=model_config.get_freeze_filter(),
        wandb_enabled=False,
    )
    return _data_loader.create_data_loader(config, shuffle=False, num_batches=2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--predicted-sidecar", required=True)
    parser.add_argument("--no-phase-sidecar", required=True)
    parser.add_argument("--shuffled-sidecar", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    conditions = {
        "por_no_phase": args.no_phase_sidecar,
        "por_predicted_phase": args.predicted_sidecar,
        "por_shuffled_routing": args.shuffled_sidecar,
    }
    model_config = pi0_config.Pi0Config(
        pi05=True,
        action_horizon=10,
        discrete_state_input=False,
        train_spatial_augmentation=False,
        por=True,
    )
    batches = {}
    metadata = {}
    for condition, sidecar in conditions.items():
        print(f"loading batches: {condition}", flush=True)
        loaded = list(make_loader(model_config, sidecar, batch_size=args.batch_size).iter_with_metadata())
        batches[condition] = [(sanitize(obs), actions) for obs, actions, _ in loaded]
        metadata[condition] = [list(host.sample_ids) for _, _, host in loaded]
    reference_metadata = metadata["por_predicted_phase"]
    paired_sample_ids = all(value == reference_metadata for value in metadata.values())
    if not paired_sample_ids:
        raise ValueError("Stage 3B conditions produced different batch sample IDs")

    # Verify all non-POR model inputs and action targets are identical.
    paired_numeric_inputs = True
    reference_batches = batches["por_predicted_phase"]
    for condition_batches in batches.values():
        for (reference_obs, reference_actions), (actual_obs, actual_actions) in zip(
            reference_batches, condition_batches, strict=True
        ):
            paired_numeric_inputs &= bool(jnp.array_equal(reference_actions, actual_actions))
            paired_numeric_inputs &= bool(jnp.array_equal(reference_obs.state, actual_obs.state))
            paired_numeric_inputs &= bool(jnp.array_equal(reference_obs.tokenized_prompt, actual_obs.tokenized_prompt))
            for name in reference_obs.images:
                paired_numeric_inputs &= bool(jnp.array_equal(reference_obs.images[name], actual_obs.images[name]))
    if not paired_numeric_inputs:
        raise ValueError("Stage 3B conditions differ outside POR sidecar inputs")

    print("restoring official pi0.5 parameters", flush=True)
    base_params = _model.restore_params(args.checkpoint, dtype=jnp.bfloat16)
    trainable_filter = nnx.All(nnx.Param, nnx.Not(model_config.get_freeze_filter()))
    frozen_filter = nnx.All(nnx.Param, model_config.get_freeze_filter())
    schedule = optax.linear_schedule(0.0, 1e-4, 100)
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(schedule, weight_decay=1e-6))

    @nnx.jit
    def train_step(model, opt_state, observation, actions, noise, flow_time):
        def loss_fn(candidate):
            loss, _ = candidate.compute_loss_with_diagnostics(
                jax.random.key(900),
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

    fixed_noise_time = []
    for step, (_, actions) in enumerate(reference_batches):
        noise = jax.random.normal(jax.random.key(700 + step), actions.shape)
        flow_time = jnp.linspace(0.2 + 0.1 * step, 0.8 + 0.1 * step, args.batch_size)
        fixed_noise_time.append((noise, flow_time))

    initial_adapter_sha = {}
    frozen_reference_sha = None
    condition_reports = {}
    for condition in conditions:
        print(f"training: {condition}", flush=True)
        model = model_config.load(base_params, allow_missing_optional_adapter_params=True)
        trainable = nnx.state(model, trainable_filter)
        initial_adapter_sha[condition] = state_sha256(trainable)
        trainable_parameter_count = sum(variable.value.size for _, variable in trainable.flat_state().items())
        frozen_state = nnx.state(model, frozen_filter)
        if frozen_reference_sha is None:
            frozen_reference_sha = state_sha256(frozen_state)
        opt_state = optimizer.init(trainable)
        steps = []
        for step, ((observation, actions), (noise, flow_time)) in enumerate(
            zip(batches[condition], fixed_noise_time, strict=True), start=1
        ):
            start = time.perf_counter()
            loss, grad_norm, opt_state = train_step(model, opt_state, observation, actions, noise, flow_time)
            jax.block_until_ready(loss)
            steps.append(
                {
                    "step": step,
                    "loss": float(loss),
                    "gradient_norm": float(grad_norm),
                    "wall_seconds": time.perf_counter() - start,
                }
            )
            print(f"{condition} step={step} loss={float(loss):.6f}", flush=True)

        trained_state = nnx.state(model, trainable_filter)
        trained_adapter_sha = state_sha256(trained_state)
        frozen_after_sha = state_sha256(nnx.state(model, frozen_filter))
        frozen_references_unchanged = frozen_after_sha == frozen_reference_sha
        checkpoint_path = args.output_dir / f"{condition}_step2_adapter.npz"
        checkpoint_contract = save_adapter(checkpoint_path, trained_state)
        final_observation, final_actions = batches[condition][-1]
        final_noise, final_time = fixed_noise_time[-1]
        trained_loss = jnp.mean(
            model.compute_loss_with_diagnostics(
                jax.random.key(901),
                final_observation,
                final_actions,
                noise=final_noise,
                time=final_time,
            )[0]
        )
        jax.block_until_ready(trained_loss)
        del model, trained_state, trainable, opt_state
        gc.collect()

        reloaded = model_config.load(base_params, allow_missing_optional_adapter_params=True)
        reload_contract = restore_adapter(reloaded, checkpoint_path, trainable_filter)
        reloaded_loss = jnp.mean(
            reloaded.compute_loss_with_diagnostics(
                jax.random.key(902),
                final_observation,
                final_actions,
                noise=final_noise,
                time=final_time,
            )[0]
        )
        jax.block_until_ready(reloaded_loss)
        memory_stats = jax.devices()[0].memory_stats() or {}
        condition_reports[condition] = {
            "steps": steps,
            "trainable_parameter_count": int(trainable_parameter_count),
            "initial_adapter_sha256": initial_adapter_sha[condition],
            "trained_adapter_sha256": trained_adapter_sha,
            "adapter_updated": initial_adapter_sha[condition] != trained_adapter_sha,
            "frozen_references_unchanged": frozen_references_unchanged,
            "frozen_sha256": frozen_after_sha,
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "checkpoint_contract_strict": checkpoint_contract == reload_contract,
            "reload_loss_max_abs_error": float(jnp.abs(trained_loss - reloaded_loss)),
            "peak_bytes_in_use": int(memory_stats.get("peak_bytes_in_use", 0)),
        }
        del reloaded
        gc.collect()

    same_initialization = len(set(initial_adapter_sha.values())) == 1
    finite_steps = all(
        np.isfinite(step[metric])
        for result in condition_reports.values()
        for step in result["steps"]
        for metric in ("loss", "gradient_norm", "wall_seconds")
    )
    gates = {
        "paired_sample_ids": paired_sample_ids,
        "paired_non_por_inputs": paired_numeric_inputs,
        "same_adapter_initialization": same_initialization,
        "finite_steps": finite_steps,
        "all_adapters_updated": all(result["adapter_updated"] for result in condition_reports.values()),
        "all_frozen_references_unchanged": all(
            result["frozen_references_unchanged"] for result in condition_reports.values()
        ),
        "all_checkpoints_strict_reload": all(
            result["checkpoint_contract_strict"] for result in condition_reports.values()
        ),
        "all_reload_losses_exact": all(
            result["reload_loss_max_abs_error"] == 0.0 for result in condition_reports.values()
        ),
    }
    report = {
        "status": "PASS" if all(gates.values()) else "FAIL",
        "scope": "STAGE3B_TWO_STEP_DRY_RUN_NO_ACTION_QUALITY_CLAIM",
        "batch_size": args.batch_size,
        "sample_ids": reference_metadata,
        "gates": gates,
        "conditions": condition_reports,
        "script_sha256": sha256_file(Path(__file__)),
        "device": [str(device) for device in jax.devices()],
    }
    output = args.output_dir / "report.json"
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
