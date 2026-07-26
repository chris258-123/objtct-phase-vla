#!/usr/bin/env python3
"""Train the episode-recurrent object-addressed progress query."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch

from openpi.training.progress_query import NULL_SLOT
from openpi.training.progress_query import ObjectProgressQuery
from openpi.training.progress_query import ProgressQueryConfig
from openpi.training.progress_query import progress_query_loss
from openpi.training.progress_query_data import ProgressEpisodeBatch
from openpi.training.progress_query_data import ProgressNormalization
from openpi.training.progress_query_data import ProgressQuerySources
from object_progress_oof import episode_sha256
from object_progress_oof import load_episode_list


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
        "output_dir",
    ):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--query-stride", type=int, default=5)
    parser.add_argument("--episodes-per-step", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-train-episodes", type=int)
    parser.add_argument("--max-val-episodes", type=int)
    parser.add_argument("--train-episodes", type=Path)
    parser.add_argument("--validation-episodes", type=Path)
    parser.add_argument("--heldout-episodes", type=Path)
    parser.add_argument("--fold", type=int)
    parser.add_argument("--fold-assignment-sha256")
    parser.add_argument("--oof-plan-sha256")
    parser.add_argument("--selected-epoch", type=int)
    parser.add_argument("--deployment-refit", action="store_true")
    return parser.parse_args()


def source_episode_name_map(sources: ProgressQuerySources) -> dict[str, int]:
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


def deployment_refit_population(sources: ProgressQuerySources) -> tuple[list[str], list[int]]:
    episode_ids_by_name = source_episode_name_map(sources)
    return list(episode_ids_by_name), list(episode_ids_by_name.values())


def normalization_for_episode_ids(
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


def resolve_episode_ids(
    sources: ProgressQuerySources, path: Path, label: str
) -> tuple[list[str], list[int]]:
    names = load_episode_list(path)
    by_name = source_episode_name_map(sources)
    unknown = sorted(set(names) - set(by_name))
    if unknown:
        raise ValueError(f"{label} contains episodes absent from query sources: {unknown[:3]}")
    return names, [by_name[name] for name in names]


def _tensor(value: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(value).to(device=device, non_blocking=True)


def episode_tensors(batch: ProgressEpisodeBatch, device: torch.device) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    inputs = {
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
    targets = {
        "phase": _tensor(batch.phase.astype(np.int64), device),
        "primitive": _tensor(batch.primitive.astype(np.int64), device),
        "skill": _tensor(batch.skill.astype(np.int64), device),
        "transition": _tensor(batch.transition, device),
        "completion": _tensor(batch.completion, device),
        "role_address": _tensor(batch.role_address.astype(np.int64), device),
        "role_valid": _tensor(batch.role_valid, device),
        "uncertainty": _tensor(batch.uncertainty, device),
    }
    return inputs, targets


def macro_f1(target: np.ndarray, prediction: np.ndarray) -> float:
    scores = []
    for label in np.unique(target):
        true_positive = int(np.sum((target == label) & (prediction == label)))
        false_positive = int(np.sum((target != label) & (prediction == label)))
        false_negative = int(np.sum((target == label) & (prediction != label)))
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(2 * true_positive / denominator)
    return float(np.mean(scores))


def per_class_f1(target: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    scores = {}
    for label in np.unique(target):
        true_positive = int(np.sum((target == label) & (prediction == label)))
        false_positive = int(np.sum((target != label) & (prediction == label)))
        false_negative = int(np.sum((target == label) & (prediction != label)))
        denominator = 2 * true_positive + false_positive + false_negative
        scores[str(int(label))] = 2 * true_positive / denominator
    return scores


def binary_f1(target: np.ndarray, prediction: np.ndarray) -> float:
    true_positive = int(np.sum(target & prediction))
    false_positive = int(np.sum(~target & prediction))
    false_negative = int(np.sum(target & ~prediction))
    return 2 * true_positive / (2 * true_positive + false_positive + false_negative)


@torch.no_grad()
def evaluate(
    model: ObjectProgressQuery,
    sources: ProgressQuerySources,
    episodes: list[int],
    *,
    stride: int,
    normalization,
    device: torch.device,
) -> dict[str, float | int]:
    model.eval()
    totals: dict[str, float] = {}
    queries = 0
    predictions: dict[str, list[np.ndarray]] = {
        name: [] for name in ("phase", "primitive", "skill", "transition", "role_address")
    }
    targets: dict[str, list[np.ndarray]] = {
        name: [] for name in ("phase", "primitive", "skill", "transition", "role_address", "role_valid", "uncertainty")
    }
    for episode in episodes:
        batch = sources.load_episode(episode, stride=stride, normalization=normalization)
        inputs, target = episode_tensors(batch, device)
        output = model.forward_episode(
            **inputs,
            initial_belief=model.initial_belief(device=device),
        )
        losses = progress_query_loss(output, target)
        count = len(batch.phase)
        queries += count
        for name, value in losses.items():
            totals[name] = totals.get(name, 0.0) + float(value) * count
        predictions["phase"].append(output.phase_logits.argmax(-1).cpu().numpy())
        predictions["primitive"].append(output.primitive_logits.argmax(-1).cpu().numpy())
        predictions["skill"].append(output.skill_logits.argmax(-1).cpu().numpy())
        predictions["transition"].append((output.transition_logits >= 0).cpu().numpy())
        predictions["role_address"].append(output.role_address_logits.argmax(-1).cpu().numpy())
        for name, values in targets.items():
            values.append(getattr(batch, name))
    prediction = {name: np.concatenate(values) for name, values in predictions.items()}
    target = {name: np.concatenate(values) for name, values in targets.items()}
    certain = ~target["uncertainty"]
    observable = certain[:, None] & target["role_valid"] & (target["role_address"] < NULL_SLOT)
    metrics: dict[str, float | int] = {
        "episodes": len(episodes),
        "queries": queries,
        "phase_accuracy": float(np.mean(prediction["phase"][certain] == target["phase"][certain])),
        "primitive_macro_f1": macro_f1(target["primitive"][certain], prediction["primitive"][certain]),
        "primitive_per_class_f1": per_class_f1(target["primitive"][certain], prediction["primitive"][certain]),
        "skill_accuracy": float(np.mean(prediction["skill"][certain] == target["skill"][certain])),
        "transition_f1": binary_f1(target["transition"], prediction["transition"]),
        "visible_role_address_top1": float(
            np.mean(prediction["role_address"][observable] == target["role_address"][observable])
        ),
        "visible_role_queries": int(observable.sum()),
    }
    metrics.update({f"loss_{name}": value / queries for name, value in totals.items()})
    return metrics


def write_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_checkpoint(
    path: Path,
    *,
    model: ObjectProgressQuery,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    config: dict[str, Any],
    normalization: dict[str, list[float]],
    source_fingerprints: dict[str, str],
    metrics: dict[str, Any],
) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config,
            "normalization": normalization,
            "source_fingerprints": source_fingerprints,
            "metrics": metrics,
            "deployment_refit": config["deployment_refit"],
        },
        temporary,
    )
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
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
    if args.train_episodes is not None or args.validation_episodes is not None or args.heldout_episodes is not None:
        if args.train_episodes is None or args.validation_episodes is None or args.heldout_episodes is None:
            raise ValueError("OOF Query runs require train, validation, and heldout episode lists")
        train_names, train_episodes = resolve_episode_ids(sources, args.train_episodes, "train episodes")
        validation_names, val_episodes = resolve_episode_ids(
            sources, args.validation_episodes, "validation episodes"
        )
        heldout_names, heldout_episodes = resolve_episode_ids(sources, args.heldout_episodes, "heldout episodes")
        if args.fold is None or args.oof_plan_sha256 is None or args.fold_assignment_sha256 is None:
            raise ValueError("OOF Query runs require fold and plan provenance")
        groups = (set(train_names), set(validation_names), set(heldout_names))
        if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
            raise ValueError("OOF Query episode groups overlap")
        if set.union(*groups) != set(source_episode_name_map(sources)):
            raise ValueError("OOF Query episode groups do not cover the authenticated release")
        if args.max_train_episodes is not None or args.max_val_episodes is not None:
            raise ValueError("OOF Query runs cannot truncate authenticated episode groups")
        normalization = normalization_for_episode_ids(sources, train_episodes)
    elif args.deployment_refit:
        if args.max_train_episodes is not None or args.max_val_episodes is not None:
            raise ValueError("Deployment Query refits cannot truncate the authenticated population")
        train_names, train_episodes = deployment_refit_population(sources)
        validation_names = list(train_names)
        val_episodes = list(train_episodes)
        heldout_names = []
        heldout_episodes = []
        normalization = normalization_for_episode_ids(sources, train_episodes)
    else:
        train_names = validation_names = heldout_names = None
        heldout_episodes = []
        normalization = sources.normalization()
        train_episodes = sources.episode_ids(0)
        val_episodes = sources.episode_ids(1)
    source_fingerprints = sources.source_fingerprints()
    if args.max_train_episodes is not None:
        train_episodes = train_episodes[: args.max_train_episodes]
    if args.max_val_episodes is not None:
        val_episodes = val_episodes[: args.max_val_episodes]

    model_config = ProgressQueryConfig()
    model = ObjectProgressQuery(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    run_config = {
        "model": asdict(model_config),
        "epochs": args.epochs,
        "query_stride": args.query_stride,
        "episodes_per_step": args.episodes_per_step,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "train_episodes": len(train_episodes),
        "val_episodes": len(val_episodes),
        "oof": args.train_episodes is not None,
        "fold": args.fold,
        "fold_assignment_sha256": args.fold_assignment_sha256,
        "oof_plan_sha256": args.oof_plan_sha256,
        "train_episodes_sha256": episode_sha256(train_names) if train_names is not None else None,
        "validation_episodes_sha256": episode_sha256(validation_names) if validation_names is not None else None,
        "heldout_episodes_sha256": episode_sha256(heldout_names) if heldout_names is not None else None,
        "train_episode_names": train_names,
        "validation_episode_names": validation_names,
        "heldout_episode_names": heldout_names,
        "deployment_refit": args.deployment_refit,
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_json(args.output_dir / "run_config.json", run_config)
    write_json(args.output_dir / "source_fingerprints.json", source_fingerprints)
    write_json(args.output_dir / "normalization.json", normalization.as_dict())

    rng = np.random.default_rng(args.seed)
    history = []
    best_score = (-1.0, -1.0, -1.0)
    selected_path = args.output_dir / "selected.pt"
    if args.selected_epoch is not None and not 1 <= args.selected_epoch <= args.epochs:
        raise ValueError("selected-epoch must be within the trained epoch range")
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = np.asarray(train_episodes)
        rng.shuffle(order)
        train_loss = 0.0
        train_queries = 0
        for start in range(0, len(order), args.episodes_per_step):
            group = order[start : start + args.episodes_per_step]
            optimizer.zero_grad(set_to_none=True)
            for episode in group:
                batch = sources.load_episode(int(episode), stride=args.query_stride, normalization=normalization)
                inputs, target = episode_tensors(batch, device)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    output = model.forward_episode(
                        **inputs,
                        initial_belief=model.initial_belief(device=device),
                    )
                    losses = progress_query_loss(output, target)
                (losses["total"] / len(group)).backward()
                count = len(batch.phase)
                train_loss += float(losses["total"].detach()) * count
                train_queries += count
            if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all() for parameter in model.parameters()):
                raise FloatingPointError("Object progress training produced a non-finite gradient")
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        val_metrics = evaluate(
            model,
            sources,
            val_episodes,
            stride=args.query_stride,
            normalization=normalization,
            device=device,
        )
        record = {
            "epoch": epoch,
            "train_loss_total": train_loss / train_queries,
            "train_queries": train_queries,
            "validation": val_metrics,
        }
        history.append(record)
        write_json(args.output_dir / "metrics.json", history)
        save_checkpoint(
            args.output_dir / "latest.pt",
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            config=run_config,
            normalization=normalization.as_dict(),
            source_fingerprints=source_fingerprints,
            metrics=record,
        )
        if args.selected_epoch == epoch:
            save_checkpoint(
                selected_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                config=run_config,
                normalization=normalization.as_dict(),
                source_fingerprints=source_fingerprints,
                metrics=record,
            )
        score = (
            float(val_metrics["primitive_macro_f1"]),
            float(val_metrics["transition_f1"]),
            float(val_metrics["visible_role_address_top1"]),
        )
        if score > best_score:
            best_score = score
            save_checkpoint(
                args.output_dir / "best.pt",
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                config=run_config,
                normalization=normalization.as_dict(),
                source_fingerprints=source_fingerprints,
                metrics=record,
            )
        print(json.dumps(record, sort_keys=True), flush=True)
    if args.selected_epoch is not None and not selected_path.is_file():
        raise RuntimeError(f"Selected Query epoch was not saved: {args.selected_epoch}")


if __name__ == "__main__":
    main()
