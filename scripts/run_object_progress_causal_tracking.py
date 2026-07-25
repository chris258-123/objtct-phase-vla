"""Select and evaluate a causal proposal tracker with frozen validation/test protocol."""

from __future__ import annotations

import argparse
from collections import Counter
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from tracking_ops import MAX_TRACKS
from tracking_ops import CausalTracker
from tracking_ops import box_iou
from tracking_ops import geometry_to_xyxy

APPEARANCE_WEIGHTS = (0.0, 0.25, 0.5)
IOU_GATES = (0.0, 0.1, 0.3)
MAX_AGES = (2, 8)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(4 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def write_json_atomic(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def build_gt_assignments(proposals, router):
    row_count, slots = proposals["proposal_mask"].shape
    assignments = np.full((row_count, slots), -1, dtype=np.int8)
    target_observations = np.zeros((row_count, slots), dtype=bool)
    proposal_boxes = geometry_to_xyxy(proposals["geometry"])
    gt_boxes = geometry_to_xyxy(router["geometry"])
    for row in range(row_count):
        proposal_indices = np.flatnonzero(proposals["proposal_mask"][row])
        gt_indices = np.flatnonzero(router["geometry"][row, :, 5] > 0)
        if not len(proposal_indices) or not len(gt_indices):
            continue
        overlaps = box_iou(proposal_boxes[row, proposal_indices], gt_boxes[row, gt_indices])
        tie_break = (
            np.arange(len(proposal_indices))[:, None] * len(gt_indices)
            + np.arange(len(gt_indices))[None, :]
        ) * 1e-8
        proposal_match, gt_match = linear_sum_assignment(-overlaps + tie_break)
        for proposal_position, gt_position in zip(proposal_match, gt_match, strict=True):
            if overlaps[proposal_position, gt_position] < 0.5:
                continue
            proposal_slot = int(proposal_indices[proposal_position])
            gt_slot = int(gt_indices[gt_position])
            assignments[row, proposal_slot] = gt_slot
            target_observations[row, proposal_slot] = bool(router["targets"][row, gt_slot])
        if row and row % 32768 == 0:
            print(f"gt_assignment_rows={row}/{row_count}", flush=True)
    return assignments, target_observations


def run_episode(rows, proposals, features, config):
    tracker = CausalTracker(**config)
    result = np.full((len(rows), proposals["proposal_mask"].shape[1]), -1, dtype=np.int32)
    boxes = geometry_to_xyxy(proposals["geometry"])
    for offset, row in enumerate(rows):
        count = int(proposals["proposal_counts"][row])
        if count:
            result[offset, :count] = tracker.update(
                boxes[row, :count], np.asarray(features[row, :count], dtype=np.float32), offset
            )
    return result, tracker.max_active_tracks


def run_split(indices, proprio, proposals, features, config, *, output=None):
    track_ids = (
        np.full((len(indices), proposals["proposal_mask"].shape[1]), -1, dtype=np.int32)
        if output is None
        else output
    )
    cursor = 0
    max_active = 0
    episode_ids = proprio["episode_indices"]
    for episode in np.unique(episode_ids[indices]):
        rows = indices[episode_ids[indices] == episode]
        episode_tracks, episode_max = run_episode(rows, proposals, features, config)
        track_ids[cursor : cursor + len(rows)] = episode_tracks
        cursor += len(rows)
        max_active = max(max_active, episode_max)
    if cursor != len(indices):
        raise ValueError("Split row accounting failed")
    return track_ids, max_active


def association_metrics(track_ids, indices, assignments, target_observations, proprio, *, target_only, max_age):
    by_track = defaultdict(Counter)
    by_gt = defaultdict(Counter)
    last_observation = {}
    continuity_total = 0
    continuity_same = 0
    observations = 0
    episode_ids = proprio["episode_indices"]
    frame_indices = proprio["frame_indices"]
    for position, row in enumerate(indices):
        episode = int(episode_ids[row])
        for proposal_slot in np.flatnonzero(assignments[row] >= 0):
            if target_only and not target_observations[row, proposal_slot]:
                continue
            gt_slot = int(assignments[row, proposal_slot])
            track_id = int(track_ids[position, proposal_slot])
            if track_id < 0:
                raise ValueError("Matched proposal lacks track id")
            observations += 1
            by_track[(episode, track_id)][gt_slot] += 1
            by_gt[(episode, gt_slot)][track_id] += 1
            key = (episode, gt_slot)
            previous = last_observation.get(key)
            if previous is not None and int(frame_indices[row]) - previous[0] <= max_age + 1:
                continuity_total += 1
                continuity_same += int(previous[1] == track_id)
            last_observation[key] = (int(frame_indices[row]), track_id)
    purity = sum(max(counter.values()) for counter in by_track.values()) / max(observations, 1)
    completeness = sum(max(counter.values()) for counter in by_gt.values()) / max(observations, 1)
    association_f1 = (
        2.0 * purity * completeness / (purity + completeness) if purity + completeness else 0.0
    )
    fragments = [len(counter) for counter in by_gt.values()]
    return {
        "matched_observations": observations,
        "track_purity": float(purity),
        "track_completeness": float(completeness),
        "association_f1": float(association_f1),
        "adjacent_pairs": continuity_total,
        "adjacent_continuity": float(continuity_same / max(continuity_total, 1)),
        "id_switch_rate": float(1.0 - continuity_same / max(continuity_total, 1)),
        "mean_fragments_per_gt": float(np.mean(fragments)) if fragments else 0.0,
    }


def evaluate_config(indices, proprio, proposals, features, assignments, target_observations, config):
    track_ids, max_active = run_split(indices, proprio, proposals, features, config)
    return {
        "config": config,
        "rows": len(indices),
        "max_active_tracks": max_active,
        "all_objects": association_metrics(
            track_ids,
            indices,
            assignments,
            target_observations,
            proprio,
            target_only=False,
            max_age=config["max_age"],
        ),
        "routing_targets": association_metrics(
            track_ids,
            indices,
            assignments,
            target_observations,
            proprio,
            target_only=True,
            max_age=config["max_age"],
        ),
    }


def prefix_invariance(proprio, proposals, features, config, validation_indices, episodes=16):
    episode_ids = proprio["episode_indices"]
    checked = 0
    for episode in np.unique(episode_ids[validation_indices])[:episodes]:
        rows = validation_indices[episode_ids[validation_indices] == episode]
        full, _ = run_episode(rows, proposals, features, config)
        for stop in sorted({max(1, len(rows) // 3), max(1, 2 * len(rows) // 3)}):
            prefix, _ = run_episode(rows[:stop], proposals, features, config)
            if not np.array_equal(prefix, full[:stop]):
                return {"passed": False, "episode": int(episode), "prefix_rows": stop}
            checked += 1
    return {"passed": True, "prefixes_checked": checked}


def main():
    parser = argparse.ArgumentParser()
    for name in (
        "proprio_dataset",
        "router_dataset",
        "proposal_dataset",
        "tracking_features",
        "tracking_feature_report",
        "output_dir",
    ):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    args = parser.parse_args()
    proprio = np.load(args.proprio_dataset, allow_pickle=False)
    router_file = np.load(args.router_dataset, allow_pickle=False)
    proposal_file = np.load(args.proposal_dataset, allow_pickle=False)
    features = np.load(args.tracking_features, mmap_mode="r")
    feature_report = json.loads(args.tracking_feature_report.read_text(encoding="utf-8"))
    manifest = str(proprio["manifest_sha256"])
    if str(router_file["manifest_sha256"]) != manifest or str(proposal_file["manifest_sha256"]) != manifest:
        raise ValueError("Manifest hashes differ")
    proposals = {
        name: proposal_file[name]
        for name in ("geometry", "proposal_mask", "proposal_counts")
    }
    if features.shape != (len(proprio["labels"]), 16, 64):
        raise ValueError("Tracking feature shape differs")
    router = {name: router_file[name] for name in ("geometry", "targets")}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    assignment_path = args.output_dir / "gt_eval_assignments.int8.npy"
    target_path = args.output_dir / "gt_eval_target_observations.bool.npy"
    if assignment_path.is_file() and target_path.is_file():
        assignments = np.load(assignment_path)
        target_observations = np.load(target_path)
    else:
        assignments, target_observations = build_gt_assignments(proposals, router)
        np.save(assignment_path, assignments, allow_pickle=False)
        np.save(target_path, target_observations, allow_pickle=False)

    validation = np.flatnonzero(proprio["split_ids"] == 1)
    test = np.flatnonzero(proprio["split_ids"] == 2)
    validation_grid = []
    for appearance_weight in APPEARANCE_WEIGHTS:
        for iou_gate in IOU_GATES:
            for max_age in MAX_AGES:
                config = {
                    "appearance_weight": appearance_weight,
                    "iou_gate": iou_gate,
                    "max_age": max_age,
                    "cosine_gate": 0.75,
                    "ema": 0.9,
                }
                result = evaluate_config(
                    validation,
                    proprio,
                    proposals,
                    features,
                    assignments,
                    target_observations,
                    config,
                )
                validation_grid.append(result)
                print(json.dumps({"validation": result}), flush=True)
    selected = max(
        validation_grid,
        key=lambda result: (
            result["routing_targets"]["association_f1"],
            result["routing_targets"]["adjacent_continuity"],
            result["all_objects"]["association_f1"],
            -result["config"]["max_age"],
            -result["config"]["appearance_weight"],
            result["config"]["iou_gate"],
        ),
    )
    selected_config = selected["config"]
    test_metrics = evaluate_config(
        test,
        proprio,
        proposals,
        features,
        assignments,
        target_observations,
        selected_config,
    )
    prefix = prefix_invariance(
        proprio, proposals, features, selected_config, validation
    )
    all_rows = np.arange(len(proprio["labels"]), dtype=np.int64)
    track_path = args.output_dir / "track_ids.int32.npy"
    track_ids = np.lib.format.open_memmap(
        track_path, mode="w+", dtype=np.int32, shape=proposals["proposal_mask"].shape
    )
    full_tracks, full_max_active = run_split(
        all_rows, proprio, proposals, features, selected_config, output=track_ids
    )
    full_tracks.flush()
    valid_assigned = bool(np.all(full_tracks[proposals["proposal_mask"]] >= 0))
    padding_minus_one = bool(np.all(full_tracks[~proposals["proposal_mask"]] == -1))
    gates = {
        "target_association_f1_ge_0_80": test_metrics["routing_targets"]["association_f1"] >= 0.80,
        "target_adjacent_continuity_ge_0_90": test_metrics["routing_targets"]["adjacent_continuity"] >= 0.90,
        "target_track_purity_ge_0_95": test_metrics["routing_targets"]["track_purity"] >= 0.95,
        "prefix_invariance_exact": prefix["passed"],
        "max_active_tracks_le_16": full_max_active <= MAX_TRACKS,
        "all_valid_proposals_assigned": valid_assigned,
        "padding_track_ids_minus_one": padding_minus_one,
        "tracking_feature_integrity": feature_report.get("status") == "PASS"
        and feature_report.get("finite") is True
        and feature_report.get("padding_zero") is True,
        "name_phase_language_inputs_absent": True,
        "test_not_used_for_selection": True,
    }
    failures = [name for name, passed in gates.items() if not passed]
    report = {
        "status": "RELEASED" if not failures else "FAILED",
        "format_version": "causal_proposal_tracker_v1",
        "manifest_sha256": manifest,
        "tracking_features_sha256": feature_report["tracking_features_sha256"],
        "gt_eval_assignments_sha256": sha256_file(assignment_path),
        "validation_selection_metric": "routing_target_association_f1",
        "test_used_for_selection": False,
        "validation_grid": validation_grid,
        "selected_validation": selected,
        "test": test_metrics,
        "prefix_invariance": prefix,
        "full_rows": len(all_rows),
        "full_max_active_tracks": full_max_active,
        "track_ids_sha256": sha256_file(track_path),
        "gates": gates,
        "failures": failures,
        "object_name_inputs": False,
        "task_language_inputs": False,
        "phase_inputs": False,
        "future_frame_inputs": False,
        "claim_boundary": "Causal proposal identity only; not Router/action/task success.",
    }
    write_json_atomic(args.output_dir / "report.json", report)
    print(json.dumps(report, indent=2), flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
