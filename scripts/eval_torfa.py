#!/usr/bin/env python3
"""Evaluate paired flow loss and TORFA structure on the fixed 512-window split."""

import argparse
import dataclasses
import json
import pathlib
import subprocess

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from openpi.models import model as _model
import openpi.models.pi0_config as pi0_config
import openpi.shared.array_typing as at
import openpi.shared.nnx_utils as nnx_utils
from openpi.training import config as _config
from openpi.training import data_loader as _data_loader
from openpi.training.libero_plus import LiberoPlusSplitManifest

_BATCH_SIZE = 8
_EVALUATION_WINDOWS = 512
_METRIC_TOTALS = (
    "box_l1_sum",
    "box_count",
    "giou_sum",
    "mask_dice_sum",
    "mask_count",
    "objectness_tp",
    "objectness_fp",
    "objectness_fn",
    "relevance_recalled",
    "relevance_count",
    "temporal_retrieval_correct",
    "temporal_retrieval_count",
    "temporal_retrieval_chance_sum",
    "id_switches",
    "id_switch_count",
)
_LOSS_NAMES = (
    "box_l1",
    "box_giou",
    "objectness",
    "mask_bce",
    "mask_dice",
    "tracking",
    "relevance",
    "structural",
)


def load_model(config: _config.TrainConfig, checkpoint: str):
    if checkpoint != "init":
        params = _model.restore_params(pathlib.Path(checkpoint) / "params")
        return config.model.load(params)

    _, init_rng = jax.random.split(jax.random.key(config.seed))
    _, model_rng = jax.random.split(init_rng)
    model = config.model.create(model_rng)
    graphdef, state = nnx.split(model)
    state = nnx_utils.state_map(
        state, config.freeze_filter, lambda param: param.replace(param.value.astype(jnp.bfloat16))
    )
    reference = state.to_pure_dict()
    params = config.weight_loader.load(reference)
    at.check_pytree_equality(expected=reference, got=params, check_shapes=True, check_dtypes=True)
    state.replace_by_pure_dict(params)
    return nnx.merge(graphdef, state)


def paired_noise_and_time(seed: int, ordinals: jax.Array, action_shape: tuple[int, int]):
    keys = jax.vmap(lambda ordinal: jax.random.fold_in(jax.random.key(seed), ordinal))(ordinals)
    split_keys = jax.vmap(lambda key: jax.random.split(key, 2))(keys)
    noise = jax.vmap(lambda key: jax.random.normal(key, action_shape))(split_keys[:, 0])
    time = jax.vmap(lambda key: jax.random.beta(key, 1.5, 1) * 0.999 + 0.001)(split_keys[:, 1])
    return noise, time


def _finalize_metrics(totals: dict[str, float]) -> dict[str, float]:
    return {
        "box_l1": totals["box_l1_sum"] / totals["box_count"],
        "mean_giou": totals["giou_sum"] / totals["box_count"],
        "mask_dice": totals["mask_dice_sum"] / totals["mask_count"],
        "objectness_f1": (2.0 * totals["objectness_tp"])
        / (2.0 * totals["objectness_tp"] + totals["objectness_fp"] + totals["objectness_fn"]),
        "top8_relevance_recall": totals["relevance_recalled"] / totals["relevance_count"],
        "temporal_retrieval": totals["temporal_retrieval_correct"] / totals["temporal_retrieval_count"],
        "temporal_retrieval_chance": totals["temporal_retrieval_chance_sum"] / totals["temporal_retrieval_count"],
        "id_switch_rate": totals["id_switches"] / totals["id_switch_count"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True, help="Checkpoint directory or 'init' for the seed-42 anchor")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    config = _config.get_config(args.config)
    if not isinstance(config.data, _config.LiberoPlusDataConfig):
        raise TypeError(f"Config {config.name!r} does not use LiberoPlusDataConfig")
    model_config = config.model
    if isinstance(model_config, pi0_config.Pi0Config) and model_config.torfa:
        model_config = dataclasses.replace(model_config, torfa_flow_weight=1.0)
    data_config = dataclasses.replace(config.data, split="evaluation")
    config = dataclasses.replace(
        config,
        model=model_config,
        data=data_config,
        batch_size=_BATCH_SIZE,
        num_workers=0,
    )
    manifest = LiberoPlusSplitManifest.load(data_config.split_manifest_path)
    if manifest.evaluation_window_count != _EVALUATION_WINDOWS:
        raise ValueError(f"Expected {_EVALUATION_WINDOWS} evaluation windows, got {manifest.evaluation_window_count}")

    model = load_model(config, args.checkpoint)
    model.eval()
    evaluate = nnx_utils.module_jit(model.compute_loss_with_diagnostics, static_argnames=("train",))
    loader = _data_loader.create_data_loader(
        config,
        shuffle=False,
        num_batches=_EVALUATION_WINDOWS // _BATCH_SIZE,
    )

    windows = []
    loss_batches = {name: [] for name in _LOSS_NAMES}
    metric_totals = dict.fromkeys(_METRIC_TOTALS, 0.0)
    for batch_index, (observation, actions) in enumerate(loader):
        first_ordinal = batch_index * _BATCH_SIZE
        ordinals = jnp.arange(first_ordinal, first_ordinal + _BATCH_SIZE, dtype=jnp.uint32)
        noise, time = paired_noise_and_time(config.seed, ordinals, actions.shape[-2:])
        loss, diagnostics = evaluate(
            jax.random.fold_in(jax.random.key(config.seed), batch_index),
            observation,
            actions,
            train=False,
            noise=noise,
            time=time,
        )
        if model_config.torfa:
            flow_per_window = np.asarray(diagnostics["torfa_flow_loss_per_window"], dtype=np.float64)
            for name in _LOSS_NAMES:
                loss_batches[name].append(float(np.asarray(diagnostics[f"torfa_{name}_loss"])))
            for name in _METRIC_TOTALS:
                metric_totals[name] += float(np.asarray(diagnostics[f"torfa_{name}"]))
        else:
            flow_per_window = np.mean(np.asarray(loss, dtype=np.float64), axis=-1)

        for offset, flow_mse in enumerate(flow_per_window):
            ordinal = first_ordinal + offset
            windows.append(
                {
                    "ordinal": ordinal,
                    "sample_id": manifest.evaluation_sample_ids[ordinal],
                    "flow_mse": float(flow_mse),
                }
            )

    flow_values = np.asarray([window["flow_mse"] for window in windows], dtype=np.float64)
    if len(windows) != _EVALUATION_WINDOWS or not np.all(np.isfinite(flow_values)):
        raise ValueError("Evaluation did not produce 512 finite per-window flow losses")
    structure = None
    if model_config.torfa:
        structure = {
            "losses": {name: float(np.mean(values)) for name, values in loss_batches.items()},
            "metrics": _finalize_metrics(metric_totals),
            "totals": metric_totals,
        }
        if not all(np.isfinite(value) for section in structure.values() for value in section.values()):
            raise ValueError("Structural evaluation produced a non-finite value")

    result = {
        "version": 1,
        "config": config.name,
        "checkpoint": args.checkpoint,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "seed": config.seed,
        "batch_size": _BATCH_SIZE,
        "manifest_fingerprint": manifest.manifest_fingerprint,
        "evaluation_fingerprint": manifest.evaluation_fingerprint,
        "index_sha256": manifest.index_sha256,
        "windows": windows,
        "aggregate": {
            "flow_mse": float(np.mean(flow_values)),
            "structure": structure,
        },
    }
    output = pathlib.Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True))
    print(json.dumps(result["aggregate"], sort_keys=True))


if __name__ == "__main__":
    main()
