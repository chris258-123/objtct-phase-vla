"""Export frozen class-agnostic RGB proposals and offline routing supervision."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from object_progress_orientation import FLIP_CONTRACT
from object_progress_orientation import OPENPI_VIEW_NAMES
from object_progress_orientation import ORIENTATION
from object_progress_orientation import SOURCE_VIEW_NAMES
from object_progress_orientation import VIEW_MAPPING
from object_progress_orientation import flip_rgb
from object_progress_orientation import orientation_fields
from object_progress_oof import episode_sha256
from object_progress_oof import load_episode_list
from object_progress_proposal_ops import IMAGE_SIZE
from object_progress_proposal_ops import MAX_PROPOSALS
from object_progress_proposal_ops import geometry_to_xyxy
from object_progress_proposal_ops import match_target_proposals
from object_progress_proposal_ops import xyxy_to_geometry
import torch
from train_object_progress_proposal_detector import create_model

MIN_TARGET_COVERAGE50 = 0.90


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def selected_episode_rows(
    proprio, episode_names: list[str], episode_list: Path | None
) -> tuple[list[str], np.ndarray]:
    selected_names = episode_names if episode_list is None else load_episode_list(episode_list)
    unknown = sorted(set(selected_names) - set(episode_names))
    if unknown:
        raise ValueError(f"Episode list contains names absent from proprio dataset: {unknown[:3]}")
    episode_indices = np.asarray(proprio["episode_indices"])
    rows = []
    for episode in selected_names:
        episode_index = episode_names.index(episode)
        episode_rows = np.flatnonzero(episode_indices == episode_index)
        if not len(episode_rows):
            raise ValueError(f"Episode has no proprio rows: {episode}")
        rows.append(episode_rows)
    return selected_names, np.concatenate(rows).astype(np.int64)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    for name in ("manifest", "proprio_dataset", "router_dataset", "checkpoint", "output_dataset", "output_report"):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--episode-list", "--episodes", dest="episode_list", type=Path)
    parser.add_argument("--fold", type=int)
    parser.add_argument("--fold-assignment-sha256")
    parser.add_argument("--oof-plan-sha256")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-rows", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    proprio = np.load(args.proprio_dataset, allow_pickle=False)
    router = np.load(args.router_dataset, allow_pickle=False)
    expected = str(proprio["manifest_sha256"])
    if manifest["manifest_sha256"] != expected or str(router["manifest_sha256"]) != expected:
        raise ValueError("Manifest hashes differ")
    if (
        str(router["orientation"]) != ORIENTATION
        or json.loads(str(router["flip_contract_json"])) != FLIP_CONTRACT
        or bool(router["future_frame_inputs"])
        or tuple(json.loads(str(router["source_views_json"]))) != tuple(SOURCE_VIEW_NAMES)
        or tuple(json.loads(str(router["openpi_views_json"]))) != tuple(OPENPI_VIEW_NAMES)
        or json.loads(str(router["view_mapping_json"])) != VIEW_MAPPING
    ):
        raise ValueError("Router dataset violates the canonical orientation contract")
    router_geometry = router["geometry"]
    router_targets = router["targets"]

    row_count = len(proprio["labels"])
    items = {item["episode"]: item for item in manifest["items"] if item["training_eligible"]}
    episode_names = [str(value) for value in proprio["episode_names"]]
    selected_episode_names, rows = selected_episode_rows(proprio, episode_names, args.episode_list)
    if args.max_rows is not None:
        if args.episode_list is not None:
            raise ValueError("max-rows cannot truncate an explicit episode list")
        rows = rows[: min(row_count, args.max_rows)]

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint["manifest_sha256"] != expected:
        raise ValueError("Checkpoint manifest differs")
    if (
        checkpoint.get("orientation") != ORIENTATION
        or checkpoint.get("flip_contract") != FLIP_CONTRACT
        or checkpoint.get("future_frame_inputs") is not False
        or checkpoint.get("source_views") != list(SOURCE_VIEW_NAMES)
        or checkpoint.get("openpi_views") != list(OPENPI_VIEW_NAMES)
        or checkpoint.get("view_mapping") != VIEW_MAPPING
    ):
        raise ValueError("Proposal checkpoint violates the canonical orientation contract")
    model = create_model()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    device = torch.device("cuda")
    model.to(device).eval()

    geometry = np.zeros((len(rows), MAX_PROPOSALS, 8), dtype=np.float16)
    proposal_mask = np.zeros((len(rows), MAX_PROPOSALS), dtype=bool)
    proposal_targets = np.zeros((len(rows), MAX_PROPOSALS), dtype=bool)
    target_to_proposal = np.full((len(rows), MAX_PROPOSALS), -2, dtype=np.int8)
    target_counts = np.zeros(len(rows), dtype=np.int8)
    matched_target_counts = np.zeros(len(rows), dtype=np.int8)
    proposal_counts = np.zeros(len(rows), dtype=np.int8)

    cursor = 0
    episode_indices = proprio["episode_indices"]
    frame_indices = proprio["frame_indices"]
    with torch.no_grad():
        for episode_index, episode_name in enumerate(episode_names):
            selected = np.flatnonzero(episode_indices[rows] == episode_index)
            if not len(selected):
                continue
            episode_rows = rows[selected]
            expected_frames = np.arange(len(episode_rows), dtype=frame_indices.dtype)
            if not np.array_equal(frame_indices[episode_rows], expected_frames):
                raise ValueError(f"Non-contiguous frame order for {episode_name}")
            item = items[episode_name]
            with h5py.File(item["hdf5_path"], "r") as handle:
                image_dataset = handle["data"][item["demo_key"]]["obs"]["agentview_rgb"]
                for start in range(0, len(episode_rows), args.batch_size):
                    stop = min(len(episode_rows), start + args.batch_size)
                    batch_rows = episode_rows[start:stop]
                    batch_rgb = flip_rgb(np.asarray(image_dataset[start:stop], dtype=np.uint8))
                    batch_images = [
                        torch.from_numpy(image.copy()).permute(2, 0, 1).float().div_(255.0).to(device)
                        for image in batch_rgb
                    ]
                    outputs = model(batch_images)
                    for row, output in zip(batch_rows, outputs, strict=True):
                        boxes_px = output["boxes"][:MAX_PROPOSALS].detach().cpu().numpy().astype(np.float32)
                        scores = output["scores"][:MAX_PROPOSALS].detach().cpu().numpy().astype(np.float32)
                        count = len(boxes_px)
                        boxes = np.clip(boxes_px / IMAGE_SIZE, 0.0, 1.0)
                        geometry[cursor, :count] = xyxy_to_geometry(boxes, scores).astype(np.float16)
                        proposal_mask[cursor, :count] = True
                        proposal_counts[cursor] = count

                        visible = router_geometry[row, :, 5] > 0
                        gt_indices = np.flatnonzero(visible)
                        gt_boxes = geometry_to_xyxy(router_geometry[row, gt_indices])
                        original_target_slots = np.flatnonzero(router_targets[row] & visible)
                        positions = {slot: index for index, slot in enumerate(gt_indices)}
                        target_gt_indices = np.asarray(
                            [positions[slot] for slot in original_target_slots], dtype=np.int64
                        )
                        positives, assignment = match_target_proposals(boxes, gt_boxes, target_gt_indices)
                        proposal_targets[cursor, :count] = positives
                        target_counts[cursor] = len(target_gt_indices)
                        matched_target_counts[cursor] = int((assignment >= 0).sum())
                        target_to_proposal[cursor, : len(assignment)] = assignment
                        cursor += 1
            print(f"episodes={episode_index + 1}/{len(episode_names)} rows={cursor}/{len(rows)}", flush=True)
            if cursor == len(rows):
                break

    if cursor != len(rows):
        raise ValueError(f"Exported {cursor} rows, expected {len(rows)}")
    args.output_dataset.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output_dataset.with_suffix(args.output_dataset.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            manifest_sha256=np.asarray(expected),
            detector_checkpoint_sha256=np.asarray(sha256_file(args.checkpoint)),
            oof=np.asarray(args.episode_list is not None, dtype=np.bool_),
            episodes_sha256=np.asarray(episode_sha256(selected_episode_names)),
            fold=np.asarray(-1 if args.fold is None else args.fold, dtype=np.int16),
            fold_assignment_sha256=np.asarray(args.fold_assignment_sha256 or ""),
            oof_plan_sha256=np.asarray(args.oof_plan_sha256 or ""),
            rows=rows,
            geometry=geometry,
            proposal_mask=proposal_mask,
            proposal_targets=proposal_targets,
            target_to_proposal=target_to_proposal,
            target_counts=target_counts,
            matched_target_counts=matched_target_counts,
            proposal_counts=proposal_counts,
            orientation=np.asarray(ORIENTATION),
            flip_contract_json=np.asarray(json.dumps(FLIP_CONTRACT, sort_keys=True)),
            future_frame_inputs=np.asarray(0, dtype=np.bool_),
            source_views_json=np.asarray(json.dumps(SOURCE_VIEW_NAMES)),
            openpi_views_json=np.asarray(json.dumps(OPENPI_VIEW_NAMES)),
            view_mapping_json=np.asarray(json.dumps(VIEW_MAPPING, sort_keys=True)),
        )
    temporary.replace(args.output_dataset)

    coverage = matched_target_counts.sum() / max(int(target_counts.sum()), 1)
    gates = {
        "target_coverage50_ge_0_90": bool(coverage >= MIN_TARGET_COVERAGE50),
        "rows_complete": cursor == len(rows),
    }
    report = {
        **orientation_fields(),
        "status": "PASS" if all(gates.values()) else "FAIL",
        "manifest_sha256": expected,
        "detector_checkpoint_sha256": sha256_file(args.checkpoint),
        "rows": len(rows),
        "canonical_row_count": row_count,
        "oof": args.episode_list is not None,
        "episodes": len(selected_episode_names),
        "episodes_sha256": episode_sha256(selected_episode_names),
        "fold": args.fold,
        "fold_assignment_sha256": args.fold_assignment_sha256,
        "oof_plan_sha256": args.oof_plan_sha256,
        "max_proposals": int(proposal_counts.max(initial=0)),
        "mean_proposals": float(proposal_counts.mean()),
        "target_boxes": int(target_counts.sum()),
        "matched_target_boxes": int(matched_target_counts.sum()),
        "micro_target_coverage50": float(coverage),
        "min_target_coverage50": MIN_TARGET_COVERAGE50,
        "gates": gates,
        "rows_without_matched_target": int((matched_target_counts == 0).sum()),
        "view": SOURCE_VIEW_NAMES[0],
        "openpi_view": OPENPI_VIEW_NAMES[0],
        "view_mapping": VIEW_MAPPING,
        "object_name_inputs": False,
        "tracking_features": False,
        "output_sha256": sha256_file(args.output_dataset),
    }
    write_json_atomic(args.output_report, report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
