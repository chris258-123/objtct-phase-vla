#!/usr/bin/env python3
"""Evaluate a released object-progress checkpoint and its offline causal gates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from train_object_progress import binary_f1
from train_object_progress import episode_tensors
from train_object_progress import evaluate
from train_object_progress import macro_f1

from openpi.training.progress_query import NULL_SLOT
from openpi.training.progress_query import ObjectProgressQuery
from openpi.training.progress_query import ProgressQueryConfig
from openpi.training.progress_query_data import ProgressNormalization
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
        "checkpoint",
        "output",
    ):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--query-stride", type=int, default=5)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def _normalization(payload: dict[str, list[float]]) -> ProgressNormalization:
    return ProgressNormalization(**{name: np.asarray(values, dtype=np.float32) for name, values in payload.items()})


@torch.no_grad()
def perturbation_gates(model, sources, episodes, *, stride, normalization, device):
    predicted = {"primitive": [], "transition": [], "address": [], "role_valid": [], "uncertainty": []}
    shuffled = {"primitive": [], "transition": []}
    swapped_address = {"prediction": [], "target": [], "valid": [], "uncertainty": []}
    rng = np.random.default_rng(20260722)
    model.eval()
    for episode in episodes:
        batch = sources.load_episode(episode, stride=stride, normalization=normalization)
        inputs, target = episode_tensors(batch, device)
        output = model.forward_episode(**inputs, initial_belief=model.initial_belief(device=device))
        predicted["primitive"].append(output.primitive_logits.argmax(-1).cpu().numpy())
        predicted["transition"].append((output.transition_logits >= 0).cpu().numpy())
        predicted["address"].append(output.role_address_logits.argmax(-1).cpu().numpy())
        predicted["role_valid"].append(batch.role_valid)
        predicted["uncertainty"].append(batch.uncertainty)

        shuffled_inputs = dict(inputs)
        permutation = torch.from_numpy(rng.permutation(len(batch.previous_action))).to(device)
        shuffled_inputs["previous_action"] = inputs["previous_action"][permutation]
        shuffled_output = model.forward_episode(
            **shuffled_inputs,
            initial_belief=model.initial_belief(device=device),
        )
        shuffled["primitive"].append(shuffled_output.primitive_logits.argmax(-1).cpu().numpy())
        shuffled["transition"].append((shuffled_output.transition_logits >= 0).cpu().numpy())

        slot_permutation = np.arange(16, dtype=np.int64)
        slot_permutation[:2] = [1, 0]
        swapped_target = batch.role_address.copy()
        visible = swapped_target < NULL_SLOT
        swapped_target[visible] = slot_permutation[swapped_target[visible]]
        swapped_address["prediction"].append(predicted["address"][-1])
        swapped_address["target"].append(swapped_target)
        swapped_address["valid"].append(batch.role_valid)
        swapped_address["uncertainty"].append(batch.uncertainty)

    target_primitive = np.concatenate([sources.sidecar.array("primitive_ids")[sources.sidecar_rows[sources.episode_ranges[episode]][::stride]] for episode in episodes])
    target_transition = np.concatenate([
        np.asarray(
            [
                bool(
                    np.any(
                        sources.sidecar.array("transition")[
                            sources.sidecar_rows[sources.episode_ranges[episode]][previous + 1 : position + 1]
                        ]
                    )
                )
                for previous, position in zip(
                    [-1, *list(np.arange(0, len(sources.episode_ranges[episode]), stride)[:-1])],
                    np.arange(0, len(sources.episode_ranges[episode]), stride),
                    strict=True,
                )
            ],
            dtype=np.bool_,
        )
        for episode in episodes
    ])
    predicted_primitive = np.concatenate(predicted["primitive"])
    shuffled_primitive = np.concatenate(shuffled["primitive"])
    predicted_transition = np.concatenate(predicted["transition"])
    shuffled_transition = np.concatenate(shuffled["transition"])
    uncertainty = np.concatenate(predicted["uncertainty"])
    certain = ~uncertainty
    address_prediction = np.concatenate(predicted["address"])
    address_target = np.concatenate(
        [sources.index.arrays["role_slot_targets"][sources.episode_ranges[episode]][::stride] for episode in episodes]
    )
    role_valid = np.concatenate(predicted["role_valid"])
    observable = certain[:, None] & role_valid & (address_target < NULL_SLOT)
    swapped_prediction = np.concatenate(swapped_address["prediction"])
    swapped_target_array = np.concatenate(swapped_address["target"])
    swapped_valid = np.concatenate(swapped_address["valid"])
    swapped_observable = observable & swapped_valid
    return {
        "predicted_primitive_macro_f1": macro_f1(target_primitive[certain], predicted_primitive[certain]),
        "shuffled_primitive_macro_f1": macro_f1(target_primitive[certain], shuffled_primitive[certain]),
        "predicted_transition_f1": binary_f1(target_transition, predicted_transition),
        "shuffled_transition_f1": binary_f1(target_transition, shuffled_transition),
        "predicted_visible_role_address_top1": float(np.mean(address_prediction[observable] == address_target[observable])),
        "swapped_visible_role_address_top1": float(
            np.mean(swapped_prediction[swapped_observable] == swapped_target_array[swapped_observable])
        ),
    }


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = ProgressQueryConfig(**checkpoint["config"]["model"])
    model = ObjectProgressQuery(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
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
    normalization = _normalization(checkpoint["normalization"])
    episodes = sources.episode_ids(2)
    predicted = evaluate(
        model,
        sources,
        episodes,
        stride=args.query_stride,
        normalization=normalization,
        device=device,
    )
    gates = perturbation_gates(
        model,
        sources,
        episodes,
        stride=args.query_stride,
        normalization=normalization,
        device=device,
    )
    report = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": checkpoint["epoch"],
        "split": "test",
        "predicted": predicted,
        "perturbation_gates": gates,
        "offline_gates": {
            "predicted_beats_shuffled_primitive": gates["predicted_primitive_macro_f1"] > gates["shuffled_primitive_macro_f1"],
            "predicted_beats_shuffled_transition": gates["predicted_transition_f1"] > gates["shuffled_transition_f1"],
            "predicted_beats_swapped_address": gates["predicted_visible_role_address_top1"] > gates["swapped_visible_role_address_top1"],
            "bypass_and_oracle_action_gates": "pending_action_adapter",
        },
    }
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
