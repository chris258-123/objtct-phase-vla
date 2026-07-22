"""Confirm one frozen Phase-token candidate on disjoint validation rows."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
from pathlib import Path

import flax.nnx as nnx
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
import torch

from openpi.shared import nnx_utils
from openpi.training import config as _config
from openpi.training import data_loader as _data_loader
from openpi.training import evidence as _evidence
from openpi.training.libero_plus import LiberoPlusDataset


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validation_loader(config, sidecar: str, sample_ids: list[str]):
    factory = dataclasses.replace(
        config.data,
        phase_only_sidecar_path=sidecar,
        phase_only_split="validation",
    )
    data_config = factory.create(Path("/tmp/phase_token_confirmation_assets"), config.model)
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


def evaluate(model, config, sidecar: str, sample_ids: list[str], *, force_uniform: bool = False) -> np.ndarray:
    @nnx.jit
    def eval_step(candidate, observation, actions, noise, flow_time):
        if force_uniform:
            observation = observation.replace(
                por_phase_probabilities=jnp.full_like(observation.por_phase_probabilities, 0.25)
            )
        return jnp.mean(
            candidate.compute_loss_with_diagnostics(
                jax.random.key(91000), observation, actions, train=False, noise=noise, time=flow_time
            )[0],
            axis=-1,
        )

    values = []
    observed_ids = []
    for batch_index, (observation, actions, metadata) in enumerate(
        validation_loader(config, sidecar, sample_ids).iter_with_metadata()
    ):
        observed_ids.extend(metadata.sample_ids)
        noise = jax.random.normal(jax.random.fold_in(jax.random.key(92000), batch_index), actions.shape)
        flow_time = jnp.linspace(0.2, 0.9, config.batch_size)
        values.append(np.asarray(jax.device_get(eval_step(model, observation, actions, noise, flow_time))))
    if observed_ids != sample_ids:
        raise ValueError("Validation loader order differs from the frozen sample list")
    return np.concatenate(values).astype(np.float64)


def bootstrap_ci(values: np.ndarray, *, seed: int, draws: int = 5_000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = np.empty(draws, dtype=np.float64)
    for draw in range(draws):
        means[draw] = np.mean(values[rng.integers(0, len(values), size=len(values))])
    return tuple(float(value) for value in np.quantile(means, [0.025, 0.975]))


def load_candidate(config, adapter_path: Path):
    initialized = config.model.create(jax.random.key(93))
    graphdef, state = nnx.split(initialized)
    state.replace_by_pure_dict(config.weight_loader.load(state.to_pure_dict()))
    state = nnx_utils.state_map(
        state,
        config.freeze_filter,
        lambda variable: variable.replace(variable.value.astype(jnp.bfloat16)),
    )
    pure = state.to_pure_dict()
    flat = flax.traverse_util.flatten_dict(pure, sep="/")
    expected = set(flax.traverse_util.flatten_dict(state.filter(config.trainable_filter).to_pure_dict(), sep="/"))
    with np.load(adapter_path, allow_pickle=False) as adapter:
        if set(adapter.files) != expected:
            raise ValueError("Adapter parameter paths differ from the Phase-token config")
        for path in expected:
            flat[path] = np.asarray(adapter[path]).astype(flat[path].dtype)
    state.replace_by_pure_dict(flax.traverse_util.unflatten_dict(flat, sep="/"))
    return nnx.merge(graphdef, state), state


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--candidate-report", type=Path, required=True)
    parser.add_argument("--validation-ids", type=Path, required=True)
    parser.add_argument("--validation-selection-report", type=Path, required=True)
    parser.add_argument("--oracle-sidecar", required=True)
    parser.add_argument("--predicted-sidecar", required=True)
    parser.add_argument("--shuffled-sidecar", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--oracle-noninferiority-margin", type=float, default=1e-4)
    args = parser.parse_args()
    if args.oracle_noninferiority_margin != 1e-4:
        raise ValueError("Confirmation margin is frozen at 1e-4")

    candidate_report = json.loads(args.candidate_report.read_text(encoding="utf-8"))
    selection_report = json.loads(args.validation_selection_report.read_text(encoding="utf-8"))
    if candidate_report.get("rollouts_run") != 0 or candidate_report.get("test_rows_read") != 0:
        raise ValueError("Candidate must be rollout- and test-unseen")
    required_candidate_gates = (
        "predicted_beats_shuffled_95ci",
        "predicted_not_worse_than_bypass_95ci",
        "uniform_is_exact_bypass",
        "frozen_parameters_unchanged",
        "frozen_ema_parameters_unchanged",
    )
    if not all(candidate_report["gates"][name] for name in required_candidate_gates):
        raise ValueError("Candidate failed a required core gate")
    if selection_report.get("status") != "PASS" or selection_report.get("overlap_with_excluded") != 0:
        raise ValueError("Confirmation validation selection is invalid")
    sample_ids = args.validation_ids.read_text(encoding="utf-8").splitlines()
    if len(sample_ids) != 2048 or len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Expected 2048 unique confirmation validation IDs")

    config = _config.get_config("phase_token_pi05_libero_matched_flow")
    model, state = load_candidate(config, args.adapter)
    model.eval()
    model.phase_token_consistency_weight = 0.0
    adapter_fingerprint = _evidence.fingerprint_trainable_params(state, config.trainable_filter)
    frozen_fingerprint = _evidence.fingerprint_frozen_params(state, config.freeze_filter)
    if adapter_fingerprint["sha256"] != candidate_report["final_ema_trainable"]["sha256"]:
        raise ValueError("Loaded adapter fingerprint differs from candidate report")
    if frozen_fingerprint["sha256"] != candidate_report["final_ema_frozen"]["sha256"]:
        raise ValueError("Loaded frozen fingerprint differs from candidate report")

    oracle = evaluate(model, config, args.oracle_sidecar, sample_ids)
    predicted = evaluate(model, config, args.predicted_sidecar, sample_ids)
    shuffled = evaluate(model, config, args.shuffled_sidecar, sample_ids)
    uniform = evaluate(model, config, args.predicted_sidecar, sample_ids, force_uniform=True)
    assert model.phase_token_adapter is not None
    model.phase_token_adapter.up_kernel.value = jnp.zeros_like(model.phase_token_adapter.up_kernel.value)
    bypass = evaluate(model, config, args.predicted_sidecar, sample_ids)

    pred_shuffle = predicted - shuffled
    pred_bypass = predicted - bypass
    oracle_pred = oracle - predicted
    pred_shuffle_ci = bootstrap_ci(pred_shuffle, seed=93001)
    pred_bypass_ci = bootstrap_ci(pred_bypass, seed=93002)
    oracle_pred_ci = bootstrap_ci(oracle_pred, seed=93003)
    uniform_bypass_max = float(np.max(np.abs(uniform - bypass)))
    gates = {
        "all_losses_finite": all(np.isfinite(values).all() for values in (oracle, predicted, shuffled, uniform, bypass)),
        "predicted_beats_shuffled_95ci": pred_shuffle_ci[1] < 0.0,
        "predicted_not_worse_than_bypass_95ci": pred_bypass_ci[1] <= 0.0,
        "oracle_n_inferior_to_predicted_1e_4": oracle_pred_ci[1] <= args.oracle_noninferiority_margin,
        "uniform_is_exact_bypass": uniform_bypass_max == 0.0,
        "candidate_adapter_hash_matches": adapter_fingerprint["sha256"]
        == candidate_report["final_ema_trainable"]["sha256"],
        "frozen_baseline_hash_matches": frozen_fingerprint["sha256"]
        == candidate_report["final_ema_frozen"]["sha256"],
    }
    report = {
        "status": "PASS" if all(gates.values()) else "FAIL",
        "scope": "PHASE_TOKEN_FRESH_VALIDATION_CONFIRMATION_NO_TEST_NO_ROLLOUT",
        "gates": gates,
        "adapter": str(args.adapter.resolve()),
        "adapter_file_sha256": sha256_file(args.adapter),
        "adapter_parameter_sha256": adapter_fingerprint["sha256"],
        "frozen_parameter_sha256": frozen_fingerprint["sha256"],
        "candidate_report_sha256": sha256_file(args.candidate_report),
        "validation_selection_report_sha256": sha256_file(args.validation_selection_report),
        "validation_ids_sha256": hashlib.sha256(("\n".join(sample_ids) + "\n").encode()).hexdigest(),
        "validation_rows": len(sample_ids),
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
        "oracle_noninferiority_margin": args.oracle_noninferiority_margin,
        "uniform_minus_bypass_max_abs": uniform_bypass_max,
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
