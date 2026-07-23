"""Counterfactual Phase-input diagnostic for a frozen trained adapter."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from flax import traverse_util
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import torch

from openpi.models import model as _model
from openpi.models import pi0_config
from openpi.training import config as _config
from openpi.training import data_loader as _data_loader
from openpi.training.libero_plus import LiberoPlusDataset


def loader(model_config, sidecar: str, sample_ids: list[str], batch_size: int):
    factory = _config.LiberoPlusDataConfig(
        assets=_config.AssetsConfig(
            assets_dir="/root/autodl-tmp/slotvla_project/checkpoints/pi05_libero/assets",
            asset_id="physical-intelligence/libero",
        ),
        split=None,
        phase_only_sidecar_path=sidecar,
        phase_only_split="validation",
        phase_only_inputs_only=True,
    )
    data_config = factory.create(Path("/tmp/phase_only_sensitivity_assets"), model_config)
    dataset = LiberoPlusDataset(
        data_config.libero_plus_index,
        max_objects=data_config.libero_plus_max_objects,
        phase_only_sidecar=data_config.libero_plus_phase_only_sidecar,
        phase_only_split="validation",
        phase_only_inputs_only=True,
    )
    row_by_id = {
        f"{entry.suite}/{entry.task}/{entry.demo}/{entry.frame}": index
        for index, entry in enumerate(dataset.entries)
    }
    missing = [sample_id for sample_id in sample_ids if sample_id not in row_by_id]
    if missing:
        raise ValueError(f"Missing validation IDs: {len(missing)}")
    subset = torch.utils.data.Subset(dataset, [row_by_id[sample_id] for sample_id in sample_ids])
    return _data_loader.create_torch_data_loader(
        data_config,
        model_config,
        action_horizon=model_config.action_horizon,
        batch_size=batch_size,
        shuffle=False,
        num_batches=len(sample_ids) // batch_size,
        num_workers=2,
        seed=17,
        dataset=subset,
    )


def restore_adapter(model, adapter_path: Path, trainable_filter) -> None:
    target = nnx.state(model, trainable_filter)
    target_contract = {
        "/".join(str(part) for part in path): (value.value.shape, value.value.dtype)
        for path, value in target.flat_state().items()
    }
    with np.load(adapter_path, allow_pickle=False) as saved:
        saved_contract = {name: (saved[name].shape, saved[name].dtype) for name in saved.files}
        if saved_contract != target_contract:
            raise ValueError("Adapter checkpoint contract differs from the Phase-only model")
        pure = traverse_util.unflatten_dict(
            {tuple(name.split("/")): jnp.asarray(saved[name]) for name in saved.files}
        )
    target.replace_by_pure_dict(pure)
    nnx.update(model, target)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--validation-sample-ids", type=Path, required=True)
    parser.add_argument("--sidecar-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--rows", type=int, default=8)
    args = parser.parse_args()
    sample_ids = args.validation_sample_ids.read_text(encoding="utf-8").splitlines()[: args.rows]
    if not sample_ids or len(sample_ids) % args.batch_size:
        raise ValueError("Validation IDs must be non-empty and batch aligned")
    config = pi0_config.Pi0Config(
        pi05=True,
        action_horizon=10,
        discrete_state_input=False,
        train_spatial_augmentation=False,
        phase_only=True,
    )
    params = _model.restore_params(args.checkpoint, dtype=jnp.bfloat16)
    model = config.load(params, allow_missing_optional_adapter_params=True)
    trainable_filter = nnx.All(nnx.Param, nnx.Not(config.get_freeze_filter()))
    restore_adapter(model, args.adapter, trainable_filter)
    conditions = ("zero", "oracle", "predicted", "shuffled")
    loaders = {
        condition: loader(
            config, str(args.sidecar_root / f"sidecar_{condition}"), sample_ids, args.batch_size
        ).iter_with_metadata()
        for condition in conditions
    }
    prefix_delta_sums = {condition: 0.0 for condition in conditions}
    observed = {condition: [] for condition in conditions}
    for batch_index in range(len(sample_ids) // args.batch_size):
        batches = {condition: next(loaders[condition]) for condition in conditions}
        reference_observation, reference_actions, reference_metadata = batches["zero"]
        for condition, (observation, actions, metadata) in batches.items():
            if metadata.sample_ids != reference_metadata.sample_ids:
                raise ValueError("Counterfactual loaders changed sample order")
            if not jnp.array_equal(actions, reference_actions) or not jnp.array_equal(observation.state, reference_observation.state):
                raise ValueError("Counterfactual loaders differ outside Phase input")
            observed[condition].extend(metadata.sample_ids)
        zero_prefix = model.embed_prefix(reference_observation)[0]
        for condition, (observation, actions, _) in batches.items():
            prefix = model.embed_prefix(observation)[0]
            delta = jnp.sqrt(jnp.mean(jnp.square(prefix.astype(jnp.float32) - zero_prefix.astype(jnp.float32))))
            prefix_delta_sums[condition] += float(jax.device_get(delta)) * args.batch_size
    if any(observed[condition] != sample_ids for condition in conditions):
        raise ValueError("Counterfactual validation coverage changed")
    report = {
        "status": "PASS",
        "scope": "PHASE_ONLY_COUNTERFACTUAL_INPUT_SENSITIVITY_NO_ROLLOUT",
        "adapter": str(args.adapter),
        "rows": len(sample_ids),
        "prefix_rms_delta_vs_zero": {condition: prefix_delta_sums[condition] / len(sample_ids) for condition in conditions},
        "sample_ids_sha256": __import__("hashlib").sha256("\n".join(sample_ids).encode()).hexdigest(),
        "test_rows_read": 0,
        "rollouts_run": 0,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
