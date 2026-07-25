#!/usr/bin/env python3
"""Export causal ObjectProgressQuery state for action-model training."""

from __future__ import annotations

import argparse
from dataclasses import fields
import hashlib
import json
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
import torch

from openpi.training.libero_plus import LiberoPlusIndex
from openpi.training.object_progress_sidecar import ACTION_HORIZON
from openpi.training.object_progress_sidecar import ARRAY_SPECS
from openpi.training.object_progress_sidecar import FLIP_CONTRACT
from openpi.training.object_progress_sidecar import OPENPI_VIEW_NAMES
from openpi.training.object_progress_sidecar import ORIENTATION
from openpi.training.object_progress_sidecar import SCHEMA
from openpi.training.object_progress_sidecar import SOURCE_VIEW_NAMES
from openpi.training.object_progress_sidecar import VIEW_MAPPING
from openpi.training.object_progress_sidecar import ObjectProgressSidecar
from openpi.training.object_progress_sidecar import file_sha256
from openpi.training.object_progress_sidecar import resolve_query_stride
from openpi.training.object_progress_sidecar import validate_orientation_source_report
from openpi.training.progress_query import ObjectProgressQuery
from openpi.training.progress_query import ProgressQueryConfig
from openpi.training.progress_query_data import ProgressNormalization
from openpi.training.progress_query_data import ProgressQuerySources
from openpi.training.progress_query_data import fixed_query_positions
from openpi.training.progress_sidecar import validate_annotation_approval_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "sidecar_dir",
        "index_dir",
        "proprio",
        "visual_features",
        "visual_features_summary",
        "language_features",
        "learned_slots",
        "learned_slots_report",
        "tracked_slots",
        "checkpoint",
        "serialization_normalization",
        "annotation_approval_report",
        "libero_plus_index",
        "output_dir",
    ):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--query-stride", type=int)
    parser.add_argument("--episode-split", type=int, choices=(0, 1, 2))
    parser.add_argument("--fold", type=int)
    parser.add_argument("--fold-assignment-sha256")
    parser.add_argument("--oof-plan-sha256")
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def _canonical_bytes(payload: Any) -> bytes:
    return (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _write_json(path: Path, payload: Any) -> None:
    path.write_bytes(_canonical_bytes(payload))


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _tensor(value: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(value).to(device=device, non_blocking=True)


def _episode_inputs(batch, device: torch.device) -> dict[str, torch.Tensor]:
    return {
        name: _tensor(getattr(batch, name), device)
        for name in (
            "visual_history",
            "history_valid",
            "tracked_slots",
            "geometry",
            "slot_mask",
            "proprio_history",
            "previous_action",
            "previous_action_valid",
            "language",
        )
    }



def _episode_name_map(sources: ProgressQuerySources) -> dict[str, int]:
    result = {}
    for episode_id, rows in sources.episode_ranges.items():
        source_rows = np.asarray(sources.source_rows[rows], dtype=np.int64)
        canonical_episode_ids = np.asarray(sources.legacy_episode_indices[source_rows], dtype=np.int64)
        if len(np.unique(canonical_episode_ids)) != 1:
            raise ValueError(f"Query episode {episode_id} maps to multiple canonical proprio episodes")
        episode_name = str(sources.episode_names[int(canonical_episode_ids[0])])
        if episode_name in result:
            raise ValueError(f"Duplicate source episode name: {episode_name}")
        result[episode_name] = int(episode_id)
    return result


def _authenticate_oof_contract(
    args: argparse.Namespace,
    sources: ProgressQuerySources,
    checkpoint_config: dict[str, Any],
    index_report: dict[str, Any],
) -> tuple[bool, list[int], list[str]]:
    oof = checkpoint_config.get("oof") is True
    cli_values = (args.episode_split, args.fold, args.fold_assignment_sha256, args.oof_plan_sha256)
    if oof:
        if any(value is None for value in cli_values) or args.episode_split != 2:
            raise ValueError("OOF export requires heldout split 2 and complete fold provenance")
        for field, actual in (
            ("fold", args.fold),
            ("fold_assignment_sha256", args.fold_assignment_sha256),
            ("oof_plan_sha256", args.oof_plan_sha256),
        ):
            if checkpoint_config.get(field) != actual or index_report.get(field) != actual:
                raise ValueError(f"OOF {field} differs across CLI, checkpoint, and query index")
        heldout_names = checkpoint_config.get("heldout_episode_names")
        if not isinstance(heldout_names, list) or not heldout_names:
            raise ValueError("OOF checkpoint has no authenticated heldout episode list")
        if checkpoint_config.get("heldout_episodes_sha256") != _sha256_bytes(
            ("\n".join(heldout_names) + "\n").encode()
        ):
            raise ValueError("OOF checkpoint heldout episode hash differs")
        name_to_id = _episode_name_map(sources)
        if set(heldout_names) - set(name_to_id):
            raise ValueError("OOF checkpoint heldout episodes are absent from the query index")
        episode_ids = [name_to_id[name] for name in heldout_names]
        selected_names = [
            name
            for name, episode in name_to_id.items()
            if int(sources.split_ids[sources.episode_ranges[episode][0]]) == 2
        ]
        if set(selected_names) != set(heldout_names):
            raise ValueError("OOF query-index heldout membership differs from the checkpoint")
        return True, episode_ids, heldout_names
    if any(value is not None for value in cli_values):
        raise ValueError("Non-OOF checkpoint cannot be exported with OOF arguments")
    return False, sorted(sources.episode_ranges), sorted(_episode_name_map(sources))


def _normalization_for_episode_ids(
    sources: ProgressQuerySources, episode_ids: list[int]
) -> ProgressNormalization:
    rows = np.concatenate([sources.episode_ranges[episode] for episode in episode_ids]).astype(np.int64)
    source_rows = np.asarray(sources.source_rows[rows])
    proprio = sources.full_proprio[source_rows]
    valid_action = np.asarray(sources.index.arrays["previous_action_valid"][rows])
    actions = np.asarray(sources.index.arrays["previous_actions"][rows][valid_action], dtype=np.float32)
    geometry = sources.tracked_geometry[source_rows]
    visible_geometry = geometry[sources.tracked_slot_mask[source_rows]]
    return ProgressNormalization(
        proprio_mean=proprio.mean(axis=0),
        proprio_std=np.maximum(proprio.std(axis=0), 1e-6),
        action_mean=actions.mean(axis=0),
        action_std=np.maximum(actions.std(axis=0), 1e-6),
        geometry_mean=visible_geometry.mean(axis=0),
        geometry_std=np.maximum(visible_geometry.std(axis=0), 1e-6),
    )
def _normalization_from_checkpoint(payload: dict[str, Any]) -> ProgressNormalization:
    required = {field.name for field in fields(ProgressNormalization)}
    if set(payload) != required:
        raise ValueError(f"Checkpoint normalization fields differ from the released contract: {set(payload)}")
    normalization = ProgressNormalization(**{name: np.asarray(payload[name], dtype=np.float32) for name in required})
    expected_shapes = {
        "proprio_mean": (8,),
        "proprio_std": (8,),
        "action_mean": (7,),
        "action_std": (7,),
        "geometry_mean": (8,),
        "geometry_std": (8,),
    }
    for name, shape in expected_shapes.items():
        value = getattr(normalization, name)
        if value.shape != shape or not np.all(np.isfinite(value)):
            raise ValueError(f"Checkpoint normalization {name} violates {shape} finite contract")
        if name.endswith("_std") and np.any(value <= 0):
            raise ValueError(f"Checkpoint normalization {name} must be positive")
    return normalization


def _load_normalization(path: Path) -> tuple[dict[str, Any], ProgressNormalization]:
    payload = json.loads(path.expanduser().resolve().read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Serialization normalization must be a JSON object")
    return payload, _normalization_from_checkpoint(payload)


def _authenticate_checkpoint_sources(sources: ProgressQuerySources, checkpoint: dict[str, Any]) -> dict[str, str]:
    actual = sources.source_fingerprints()
    recorded = checkpoint.get("source_fingerprints")
    if not isinstance(recorded, dict) or recorded != actual:
        raise ValueError("Progress checkpoint source fingerprints do not match the requested frozen sources")
    return actual


def _model_config(checkpoint: dict[str, Any]) -> tuple[dict[str, Any], ProgressQueryConfig]:
    run_config = checkpoint.get("config")
    if not isinstance(run_config, dict) or not isinstance(run_config.get("model"), dict):
        raise ValueError("Progress checkpoint has no model config")
    model_payload = run_config["model"]
    expected = {field.name for field in fields(ProgressQueryConfig)}
    if set(model_payload) != expected:
        raise ValueError("Progress checkpoint model config differs from ProgressQueryConfig")
    return run_config, ProgressQueryConfig(**model_payload)


def export(args: argparse.Namespace) -> ObjectProgressSidecar:
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(f"Object-progress action sidecar already exists: {output_dir}")
    if args.query_stride is not None and args.query_stride <= 0:
        raise ValueError("query-stride must be positive")
    validate_orientation_source_report(args.visual_features_summary, "Visual feature summary")
    validate_orientation_source_report(args.learned_slots_report, "Learned-slot report")
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)

    sources = ProgressQuerySources(
        sidecar_dir=args.sidecar_dir,
        index_dir=args.index_dir,
        proprio_path=args.proprio,
        visual_features_path=args.visual_features,
        visual_features_summary_path=args.visual_features_summary,
        language_features_path=args.language_features,
        learned_slots_path=args.learned_slots,
        learned_slots_report_path=args.learned_slots_report,
        tracked_slots_path=args.tracked_slots,
    )
    approval_report_sha256 = validate_annotation_approval_report(args.annotation_approval_report)
    progress_query_index_report_path = args.index_dir.expanduser().resolve() / "report.json"
    progress_query_index_report = json.loads(progress_query_index_report_path.read_text(encoding="utf-8"))
    if (
        not isinstance(progress_query_index_report, dict)
        or progress_query_index_report.get("annotation_approval_report_sha256") != approval_report_sha256
    ):
        raise ValueError("Progress-query index is not bound to the requested annotation approval report")
    libero_plus_index_path = args.libero_plus_index.expanduser().resolve()
    libero_plus_index = LiberoPlusIndex.load(libero_plus_index_path)
    if libero_plus_index.action_horizon != ACTION_HORIZON:
        raise ValueError(f"LIBERO+ index action_horizon must be exactly {ACTION_HORIZON}")
    libero_plus_index_sha256 = file_sha256(libero_plus_index_path)
    checkpoint_path = args.checkpoint.expanduser().resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError("Progress checkpoint has no model state")
    source_fingerprints = _authenticate_checkpoint_sources(sources, checkpoint)
    run_config, model_config = _model_config(checkpoint)
    query_stride = resolve_query_stride(run_config.get("query_stride"), args.query_stride)
    oof, episode_ids, episode_names = _authenticate_oof_contract(
        args, sources, run_config, progress_query_index_report
    )
    normalization_payload = checkpoint.get("normalization")
    if not isinstance(normalization_payload, dict):
        raise ValueError("Progress checkpoint has no normalization contract")
    normalization = _normalization_from_checkpoint(normalization_payload)
    serialization_payload, serialization_normalization = _load_normalization(args.serialization_normalization)
    if oof:
        name_to_id = _episode_name_map(sources)
        train_names = run_config.get("train_episode_names")
        if not isinstance(train_names, list) or not train_names or set(train_names) - set(name_to_id):
            raise ValueError("OOF checkpoint has no authenticated train episode list")
        if run_config.get("train_episodes_sha256") != _sha256_bytes(("\n".join(train_names) + "\n").encode()):
            raise ValueError("OOF checkpoint train episode hash differs")
        derived = _normalization_for_episode_ids(sources, [name_to_id[name] for name in train_names])
    else:
        derived = sources.normalization()
    for field in fields(ProgressNormalization):
        if not np.allclose(getattr(normalization, field.name), getattr(derived, field.name), atol=1e-6, rtol=1e-6):
            raise ValueError(f"Checkpoint normalization {field.name} differs from the authenticated sources")

    model = ObjectProgressQuery(model_config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    if not episode_ids:
        raise ValueError("Requested episode split contains no authenticated episodes")
    query_count = sum(
        len(fixed_query_positions(np.asarray(sources.frame_indices[sources.episode_ranges[episode]]), query_stride))
        for episode in episode_ids
    )
    if query_count <= 0:
        raise ValueError("Authenticated sources contain no action queries")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output_dir.name}.building-", dir=output_dir.parent) as temporary:
        build_dir = Path(temporary)
        arrays = {
            name: np.lib.format.open_memmap(build_dir / filename, mode="w+", dtype=dtype, shape=(query_count, *tail))
            for name, (filename, dtype, tail) in ARRAY_SPECS.items()
        }
        sample_ids: list[str] = []
        offset = 0
        with torch.inference_mode():
            for episode in episode_ids:
                batch = sources.load_episode(episode, stride=query_stride, normalization=normalization)
                output = model.forward_episode(
                    **_episode_inputs(batch, device),
                    initial_belief=model.initial_belief(device=device),
                )
                count = len(batch.slot_mask)
                rows = sources.episode_ranges[episode]
                positions = fixed_query_positions(np.asarray(sources.frame_indices[rows]), query_stride)
                sidecar_rows = np.asarray(sources.sidecar_rows[rows])[positions]
                episode_sample_ids = [sources.sidecar.sample_ids[int(row)] for row in sidecar_rows]
                if len(episode_sample_ids) != count or len(set(episode_sample_ids)) != count:
                    raise ValueError(f"Progress query identity is invalid for episode {episode}")
                phase_probabilities = output.phase_probabilities.detach().float().cpu().numpy()
                role_probabilities = output.role_probabilities.detach().float().cpu().numpy()
                query_source_rows = np.asarray(sources.source_rows[rows])[positions]
                serialized_geometry = (
                    sources.tracked_geometry[query_source_rows] - serialization_normalization.geometry_mean
                ) / serialization_normalization.geometry_std
                serialized_geometry[~batch.slot_mask] = 0
                values = {
                    "progress_phase_probabilities": phase_probabilities,
                    "progress_role_probabilities": role_probabilities,
                    "progress_visual_slots": batch.tracked_slots,
                    "progress_geometry": serialized_geometry.astype(np.float32),
                    "progress_slot_mask": batch.slot_mask,
                    "split_ids": np.full(count, batch.split_id, dtype=np.uint8),
                }
                for name, value in values.items():
                    expected = arrays[name][offset : offset + count].shape
                    if value.shape != expected:
                        raise ValueError(f"Exported {name} shape {value.shape} != {expected}")
                    arrays[name][offset : offset + count] = value
                sample_ids.extend(episode_sample_ids)
                offset += count
        if offset != query_count or len(sample_ids) != query_count or len(set(sample_ids)) != query_count:
            raise ValueError("Exported object-progress rows do not have a one-to-one sample identity")
        for array in arrays.values():
            array.flush()
        del arrays

        config_path = build_dir / "progress_config.json"
        normalization_path = build_dir / "normalization.json"
        sample_path = build_dir / "sample_ids.json"
        _write_json(config_path, run_config)
        _write_json(normalization_path, serialization_payload)
        _write_json(sample_path, sample_ids)
        records = {}
        for name, (filename, dtype, tail) in ARRAY_SPECS.items():
            records[name] = {
                "filename": filename,
                "sha256": file_sha256(build_dir / filename),
                "shape": [query_count, *tail],
                "dtype": dtype.name,
            }
        manifest_sha256 = sources.index.report.get("manifest_sha256")
        if not isinstance(manifest_sha256, str):
            raise ValueError("Progress-query index has no manifest SHA256")
        report = {
            "status": "PASS",
            "schema": SCHEMA,
            "rows": query_count,
            "manifest_sha256": manifest_sha256,
            "progress_checkpoint_sha256": file_sha256(checkpoint_path),
            "progress_config_sha256": file_sha256(config_path),
            "normalization_sha256": file_sha256(normalization_path),
            "query_normalization_sha256": _sha256_bytes(_canonical_bytes(normalization_payload)),
            "serialization_normalization_sha256": file_sha256(normalization_path),
            "orientation": ORIENTATION,
            "flip_contract": FLIP_CONTRACT,
            "source_views": list(SOURCE_VIEW_NAMES),
            "openpi_views": list(OPENPI_VIEW_NAMES),
            "view_mapping": VIEW_MAPPING,
            "query_stride": query_stride,
            "oof": oof,
            "fold": run_config.get("fold"),
            "fold_assignment_sha256": run_config.get("fold_assignment_sha256"),
            "oof_plan_sha256": run_config.get("oof_plan_sha256"),
            "episode_split": 2 if oof else None,
            "episode_count": len(episode_ids),
            "episodes_sha256": _sha256_bytes(("\n".join(episode_names) + "\n").encode()),
            "action_horizon": ACTION_HORIZON,
            "causal_episode_traversal": True,
            "future_frame_inputs": False,
            "annotation_approval_report_sha256": approval_report_sha256,
            "progress_query_index_report_sha256": file_sha256(progress_query_index_report_path),
            "libero_plus_index_sha256": libero_plus_index_sha256,
            "libero_plus_index_source_fingerprint": libero_plus_index.source_fingerprint,
            "source_fingerprints": source_fingerprints,
            "checkpoint_source_fingerprints": checkpoint["source_fingerprints"],
            "sample_ids": {
                "filename": sample_path.name,
                "rows": query_count,
                "sha256": file_sha256(sample_path),
            },
            "arrays": records,
        }
        _write_json(build_dir / "report.json", report)
        built = ObjectProgressSidecar(
            build_dir,
            annotation_approval_report=args.annotation_approval_report,
            progress_query_index_report=progress_query_index_report_path,
        )
        built.validate_libero_plus_index(
            libero_plus_index.entries,
            index_sha256=libero_plus_index_sha256,
            source_fingerprint=libero_plus_index.source_fingerprint,
            action_horizon=libero_plus_index.action_horizon,
        )
        build_dir.replace(output_dir)
    result = ObjectProgressSidecar(
        output_dir,
        annotation_approval_report=args.annotation_approval_report,
        progress_query_index_report=progress_query_index_report_path,
    )
    result.validate_libero_plus_index(
        libero_plus_index.entries,
        index_sha256=libero_plus_index_sha256,
        source_fingerprint=libero_plus_index.source_fingerprint,
        action_horizon=libero_plus_index.action_horizon,
    )
    return result


def main() -> None:
    sidecar = export(parse_args())
    print(json.dumps(sidecar.report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
