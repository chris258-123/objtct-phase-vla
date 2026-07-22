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
from openpi.training.progress_query_data import ProgressQuerySources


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
    return parser.parse_args()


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
    normalization = sources.normalization()
    source_fingerprints = sources.source_fingerprints()
    train_episodes = sources.episode_ids(0)
    val_episodes = sources.episode_ids(1)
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
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_json(args.output_dir / "run_config.json", run_config)
    write_json(args.output_dir / "source_fingerprints.json", source_fingerprints)
    write_json(args.output_dir / "normalization.json", normalization.as_dict())

    rng = np.random.default_rng(args.seed)
    history = []
    best_score = (-1.0, -1.0, -1.0)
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


if __name__ == "__main__":
    main()
