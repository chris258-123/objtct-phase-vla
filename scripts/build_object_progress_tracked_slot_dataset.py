"""Build causal tracked-memory slots as source indices into frozen proposal features."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

MAX_SLOTS = 16
MAX_AGE = 8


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


def build_episode(rows, track_ids, gt_assignments, proposal_geometry, proposal_counts, router_targets):
    source_indices = np.full((len(rows), MAX_SLOTS), -1, dtype=np.int64)
    geometry = np.zeros((len(rows), MAX_SLOTS, 8), dtype=np.float16)
    slot_mask = np.zeros((len(rows), MAX_SLOTS), dtype=bool)
    targets = np.zeros((len(rows), MAX_SLOTS), dtype=bool)
    current_visible = np.zeros((len(rows), MAX_SLOTS), dtype=bool)
    output_track_ids = np.full((len(rows), MAX_SLOTS), -1, dtype=np.int32)
    matched_target_counts = np.zeros(len(rows), dtype=np.int8)
    target_counts = router_targets[rows].sum(axis=1).astype(np.int8)
    memory = {}
    max_active = 0
    for offset, row in enumerate(rows):
        for state in memory.values():
            state["age"] += 1
        memory = {track_id: state for track_id, state in memory.items() if state["age"] <= MAX_AGE}
        count = int(proposal_counts[row])
        for proposal_slot in range(count):
            track_id = int(track_ids[row, proposal_slot])
            if track_id not in memory:
                while len(memory) >= MAX_SLOTS:
                    victim = max(
                        memory,
                        key=lambda candidate: (
                            memory[candidate]["age"],
                            -memory[candidate]["last_frame"],
                            -candidate,
                        ),
                    )
                    del memory[victim]
                memory[track_id] = {"gt_slot": -1}
            state = memory[track_id]
            state.update(
                {
                    "source": int(row * MAX_SLOTS + proposal_slot),
                    "geometry": np.asarray(proposal_geometry[row, proposal_slot], dtype=np.float32),
                    "age": 0,
                    "last_frame": offset,
                }
            )
            if gt_assignments[row, proposal_slot] >= 0:
                state["gt_slot"] = int(gt_assignments[row, proposal_slot])
        ordered = sorted(memory)
        max_active = max(max_active, len(ordered))
        track_to_output = {}
        for output_slot, track_id in enumerate(ordered):
            state = memory[track_id]
            source_indices[offset, output_slot] = state["source"]
            values = state["geometry"].copy()
            values[6] = float(state["age"] == 0)
            values[7] = state["age"] / MAX_AGE
            geometry[offset, output_slot] = values.astype(np.float16)
            slot_mask[offset, output_slot] = True
            current_visible[offset, output_slot] = state["age"] == 0
            output_track_ids[offset, output_slot] = track_id
            track_to_output[track_id] = output_slot
        for gt_slot in np.flatnonzero(router_targets[row]):
            candidates = [
                (state["age"], -state["last_frame"], track_id)
                for track_id, state in memory.items()
                if state.get("gt_slot", -1) == gt_slot
            ]
            if not candidates:
                continue
            _, _, selected_track = min(candidates)
            targets[offset, track_to_output[selected_track]] = True
            matched_target_counts[offset] += 1
    return {
        "source_indices": source_indices,
        "geometry": geometry,
        "slot_mask": slot_mask,
        "targets": targets,
        "current_visible": current_visible,
        "track_ids": output_track_ids,
        "target_counts": target_counts,
        "matched_target_counts": matched_target_counts,
        "max_active": max_active,
    }


def main():
    parser = argparse.ArgumentParser()
    for name in (
        "proprio_dataset",
        "router_dataset",
        "proposal_dataset",
        "track_ids",
        "gt_assignments",
        "output_dataset",
        "output_report",
    ):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    args = parser.parse_args()
    proprio = np.load(args.proprio_dataset, allow_pickle=False)
    router = np.load(args.router_dataset, allow_pickle=False)
    proposals = np.load(args.proposal_dataset, allow_pickle=False)
    track_ids = np.load(args.track_ids, mmap_mode="r")
    gt_assignments = np.load(args.gt_assignments, mmap_mode="r")
    manifest = str(proprio["manifest_sha256"])
    if str(router["manifest_sha256"]) != manifest or str(proposals["manifest_sha256"]) != manifest:
        raise ValueError("Manifest hashes differ")
    row_count = len(proprio["labels"])
    arrays = {
        "source_indices": np.full((row_count, MAX_SLOTS), -1, dtype=np.int64),
        "geometry": np.zeros((row_count, MAX_SLOTS, 8), dtype=np.float16),
        "slot_mask": np.zeros((row_count, MAX_SLOTS), dtype=bool),
        "targets": np.zeros((row_count, MAX_SLOTS), dtype=bool),
        "current_visible": np.zeros((row_count, MAX_SLOTS), dtype=bool),
        "track_ids": np.full((row_count, MAX_SLOTS), -1, dtype=np.int32),
        "target_counts": np.zeros(row_count, dtype=np.int8),
        "matched_target_counts": np.zeros(row_count, dtype=np.int8),
    }
    max_active = 0
    episode_ids = proprio["episode_indices"]
    for episode in np.unique(episode_ids):
        rows = np.flatnonzero(episode_ids == episode)
        result = build_episode(
            rows,
            track_ids,
            gt_assignments,
            proposals["geometry"],
            proposals["proposal_counts"],
            router["targets"],
        )
        for name, array in arrays.items():
            array[rows] = result[name]
        max_active = max(max_active, result["max_active"])
        if episode and episode % 128 == 0:
            print(f"episodes={episode}/{len(np.unique(episode_ids))}", flush=True)
    valid_sources = arrays["source_indices"][arrays["slot_mask"]]
    current_rows = np.repeat(np.arange(row_count), MAX_SLOTS)[arrays["slot_mask"].reshape(-1)]
    causal_sources = bool(np.all(valid_sources // MAX_SLOTS <= current_rows))
    positive_within_mask = bool(np.all(~arrays["targets"] | arrays["slot_mask"]))
    matched_count_consistent = bool(
        np.array_equal(arrays["matched_target_counts"], arrays["targets"].sum(axis=1))
    )
    args.output_dataset.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output_dataset.with_suffix(args.output_dataset.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, manifest_sha256=np.asarray(manifest), **arrays)
    temporary.replace(args.output_dataset)
    certain_test = (proprio["split_ids"] == 2) & ~proprio["uncertainty_mask"]
    zero_current = certain_test & (proposals["matched_target_counts"] == 0)
    recovered = zero_current & (arrays["matched_target_counts"] > 0)
    report = {
        "status": "PASS" if causal_sources and positive_within_mask and matched_count_consistent else "FAIL",
        "manifest_sha256": manifest,
        "rows": row_count,
        "max_active_slots": max_active,
        "causal_source_indices": causal_sources,
        "positive_within_mask": positive_within_mask,
        "matched_count_consistent": matched_count_consistent,
        "certain_test_zero_current_rows": int(zero_current.sum()),
        "certain_test_recovered_rows": int(recovered.sum()),
        "certain_test_recovery_rate": float(recovered.sum() / max(int(zero_current.sum()), 1)),
        "object_name_inputs": False,
        "output_sha256": sha256_file(args.output_dataset),
    }
    write_json_atomic(args.output_report, report)
    print(json.dumps(report, indent=2), flush=True)
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
