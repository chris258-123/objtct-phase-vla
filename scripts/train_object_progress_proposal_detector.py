"""Train and evaluate a class-agnostic RGB proposal detector on frozen splits."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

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
import torch
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
from torchvision.models.detection import FasterRCNN_MobileNet_V3_Large_320_FPN_Weights
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

IMAGE_SIZE = 256
MAX_PROPOSALS = 16


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


class LiberoBoxFrames(Dataset):
    def __init__(self, rows, proprio, geometry, items, episode_names, *, training: bool) -> None:
        self.rows = np.asarray(rows, dtype=np.int64)
        self.episode_indices = proprio["episode_indices"]
        self.frame_indices = proprio["frame_indices"]
        self.geometry = geometry
        self.items = items
        self.episode_names = episode_names
        self.training = training
        self._handles = {}

    def __len__(self):
        return len(self.rows)

    def _handle(self, path):
        handle = self._handles.get(path)
        if handle is None:
            handle = h5py.File(path, "r")
            self._handles[path] = handle
        return handle

    def __getitem__(self, index):
        row = int(self.rows[index])
        episode_index = int(self.episode_indices[row])
        frame = int(self.frame_indices[row])
        item = self.items[self.episode_names[episode_index]]
        obs = self._handle(item["hdf5_path"])["data"][item["demo_key"]]["obs"]
        image = (
            torch.from_numpy(flip_rgb(np.asarray(obs["agentview_rgb"][frame], dtype=np.uint8))).permute(2, 0, 1).float()
            / 255.0
        )
        visible = self.geometry[row, :, 5] > 0
        boxes = self.geometry[row, visible, :4].astype(np.float32)
        cx, cy, width, height = boxes.T
        xyxy = np.stack((cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2), axis=1)
        xyxy = np.clip(xyxy * IMAGE_SIZE, 0, IMAGE_SIZE)
        valid = (xyxy[:, 2] > xyxy[:, 0] + 1) & (xyxy[:, 3] > xyxy[:, 1] + 1)
        target = {
            "boxes": torch.from_numpy(xyxy[valid]),
            "labels": torch.ones(int(valid.sum()), dtype=torch.int64),
            "row": torch.tensor(row),
        }
        return image, target


def rows_for_episode_list(proprio, episode_names, path: Path, label: str) -> tuple[list[str], np.ndarray]:
    selected = load_episode_list(path)
    known = set(episode_names)
    unknown = sorted(set(selected) - known)
    if unknown:
        raise ValueError(f"{label} contains episodes absent from proprio dataset: {unknown[:3]}")
    episode_indices = np.asarray(proprio["episode_indices"])
    rows = []
    for episode in selected:
        episode_index = episode_names.index(episode)
        episode_rows = np.flatnonzero(episode_indices == episode_index)
        if not len(episode_rows):
            raise ValueError(f"{label} episode has no rows: {episode}")
        rows.append(episode_rows)
    return selected, np.concatenate(rows).astype(np.int64)


def deployment_refit_population(
    proprio, episode_names: list[str], *, max_train_rows: int | None, max_eval_rows: int | None
) -> tuple[list[str], np.ndarray]:
    if max_train_rows is not None or max_eval_rows is not None:
        raise ValueError("Deployment detector refits cannot truncate the authenticated population")
    monitor_rows = np.flatnonzero(np.asarray(proprio["frame_indices"]) % 3 == 0)
    return list(episode_names), monitor_rows


def collate(batch):
    return tuple(zip(*batch, strict=True))


def create_model():
    model = fasterrcnn_mobilenet_v3_large_320_fpn(weights=FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT)
    model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features, 2)
    return model


def box_iou(left, right):
    if not len(left) or not len(right):
        return np.zeros((len(left), len(right)), dtype=np.float32)
    lt = np.maximum(left[:, None, :2], right[None, :, :2])
    rb = np.minimum(left[:, None, 2:], right[None, :, 2:])
    wh = np.maximum(rb - lt, 0)
    intersection = wh[..., 0] * wh[..., 1]
    area_left = (left[:, 2] - left[:, 0]) * (left[:, 3] - left[:, 1])
    area_right = (right[:, 2] - right[:, 0]) * (right[:, 3] - right[:, 1])
    return intersection / np.maximum(area_left[:, None] + area_right[None, :] - intersection, 1e-8)


@torch.no_grad()
def evaluate(model, loader, rows, proprio, geometry, targets, device):
    model.eval()
    per_episode = defaultdict(
        lambda: {"all_hits50": 0, "all_total": 0, "target_hits50": 0, "target_hits75": 0, "target_total": 0}
    )
    proposal_counts = []
    for images, batch_targets in loader:
        outputs = model([image.to(device, non_blocking=True) for image in images])
        for output, target in zip(outputs, batch_targets, strict=True):
            row = int(target["row"])
            predicted = output["boxes"][:MAX_PROPOSALS].cpu().numpy()
            proposal_counts.append(len(predicted))
            visible = geometry[row, :, 5] > 0
            gt_c = geometry[row, visible, :4].astype(np.float32)
            cx, cy, w, h = gt_c.T
            gt = np.stack((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), axis=1) * IMAGE_SIZE
            iou = box_iou(gt, predicted)
            best = iou.max(axis=1) if len(predicted) else np.zeros(len(gt))
            episode = int(proprio["episode_indices"][row])
            record = per_episode[episode]
            record["all_hits50"] += int((best >= 0.5).sum())
            record["all_total"] += len(gt)
            slot_indices = np.flatnonzero(visible)
            target_slots = np.flatnonzero(targets[row] & visible)
            positions = {slot: pos for pos, slot in enumerate(slot_indices)}
            target_best = np.asarray([best[positions[slot]] for slot in target_slots], dtype=np.float32)
            record["target_hits50"] += int((target_best >= 0.5).sum())
            record["target_hits75"] += int((target_best >= 0.75).sum())
            record["target_total"] += len(target_best)
    valid = [value for value in per_episode.values() if value["target_total"]]
    return {
        "episodes": len(valid),
        "frames": len(rows),
        "max_proposals": max(proposal_counts, default=0),
        "mean_proposals": float(np.mean(proposal_counts)),
        "episode_macro_target_recall50": float(np.mean([v["target_hits50"] / v["target_total"] for v in valid])),
        "episode_macro_target_recall75": float(np.mean([v["target_hits75"] / v["target_total"] for v in valid])),
        "episode_macro_all_box_recall50": float(np.mean([v["all_hits50"] / v["all_total"] for v in valid])),
        "micro_target_recall50": sum(v["target_hits50"] for v in valid) / sum(v["target_total"] for v in valid),
    }
def parse_args():
    parser = argparse.ArgumentParser()
    for name in ("manifest", "proprio_dataset", "router_dataset", "output_dir"):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--max-train-rows", type=int)
    parser.add_argument("--max-eval-rows", type=int)
    parser.add_argument("--train-episodes", type=Path)
    parser.add_argument("--validation-episodes", type=Path)
    parser.add_argument("--heldout-episodes", type=Path)
    parser.add_argument("--fold", type=int)
    parser.add_argument("--fold-assignment-sha256")
    parser.add_argument("--oof-plan-sha256")
    parser.add_argument("--selected-epoch", type=int)
    parser.add_argument("--deployment-refit", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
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
    items = {item["episode"]: item for item in manifest["items"] if item["training_eligible"]}
    episode_names = [str(x) for x in proprio["episode_names"]]
    geometry = router["geometry"]
    targets = router["targets"]
    oof = any(value is not None for value in (args.train_episodes, args.validation_episodes, args.heldout_episodes))
    train_episode_names = None
    validation_episode_names = None
    heldout_episode_names = None
    if oof:
        if any(value is None for value in (args.train_episodes, args.validation_episodes, args.heldout_episodes)):
            raise ValueError("OOF detector runs require train, validation, and heldout episode lists")
        train_episode_names, train_all_rows = rows_for_episode_list(
            proprio, episode_names, args.train_episodes, "train episodes"
        )
        validation_episode_names, validation = rows_for_episode_list(
            proprio, episode_names, args.validation_episodes, "validation episodes"
        )
        heldout_episode_names, test = rows_for_episode_list(
            proprio, episode_names, args.heldout_episodes, "heldout episodes"
        )
        train = train_all_rows[proprio["frame_indices"][train_all_rows] % 3 == 0]
    elif args.deployment_refit:
        train_episode_names, monitor_rows = deployment_refit_population(
            proprio,
            episode_names,
            max_train_rows=args.max_train_rows,
            max_eval_rows=args.max_eval_rows,
        )
        validation_episode_names = list(train_episode_names)
        heldout_episode_names = []
        train = monitor_rows
        validation = monitor_rows
        test = monitor_rows
    else:
        train = np.flatnonzero((proprio["split_ids"] == 0) & (proprio["frame_indices"] % 3 == 0))
        validation = np.flatnonzero(proprio["split_ids"] == 1)
        test = np.flatnonzero(proprio["split_ids"] == 2)
    if args.max_train_rows:
        train = train[: args.max_train_rows]
    if args.max_eval_rows:
        validation = validation[: args.max_eval_rows]
        test = test[: args.max_eval_rows]
    loaders = {}
    for name, rows, training in (("train", train, True), ("validation", validation, False), ("test", test, False)):
        dataset = LiberoBoxFrames(rows, proprio, geometry, items, episode_names, training=training)
        generator = torch.Generator().manual_seed(42)
        loaders[name] = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=training,
            num_workers=args.workers,
            pin_memory=True,
            persistent_workers=args.workers > 0,
            collate_fn=collate,
            generator=generator,
        )
    device = torch.device("cuda")
    model = create_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best = -1.0
    best_path = args.output_dir / "best.pt"
    selected_path = args.output_dir / "selected.pt"
    if args.selected_epoch is not None and not 1 <= args.selected_epoch <= args.epochs:
        raise ValueError("selected-epoch must be within the trained epoch range")
    baseline = evaluate(model, loaders["validation"], validation, proprio, geometry, targets, device)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        samples = 0
        for image_batch, target_batch in loaders["train"]:
            images = [image.to(device, non_blocking=True) for image in image_batch]
            batch_targets = [{k: v.to(device) for k, v in target.items() if k != "row"} for target in target_batch]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                losses = model(images, batch_targets)
                loss = sum(losses.values())
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(optimizer)
            scaler.update()
            total += float(loss.detach()) * len(images)
            samples += len(images)
        metrics = evaluate(model, loaders["validation"], validation, proprio, geometry, targets, device)
        history.append({"epoch": epoch, "train_loss": total / samples, "validation": metrics})
        print(json.dumps(history[-1]), flush=True)
        checkpoint_payload = {
            "format_version": "class_agnostic_proposal_v1",
            "manifest_sha256": expected,
            "epoch": epoch,
            "orientation": ORIENTATION,
            "flip_contract": FLIP_CONTRACT,
            "future_frame_inputs": False,
            "source_views": list(SOURCE_VIEW_NAMES),
            "openpi_views": list(OPENPI_VIEW_NAMES),
            "view_mapping": VIEW_MAPPING,
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "oof": oof,
            "fold": args.fold,
            "fold_assignment_sha256": args.fold_assignment_sha256,
            "oof_plan_sha256": args.oof_plan_sha256,
            "train_episodes_sha256": episode_sha256(train_episode_names) if train_episode_names else None,
            "validation_episodes_sha256": episode_sha256(validation_episode_names) if validation_episode_names else None,
            "heldout_episodes_sha256": episode_sha256(heldout_episode_names) if heldout_episode_names else None,
            "train_episode_count": len(train_episode_names) if train_episode_names else None,
            "heldout_episode_count": len(heldout_episode_names) if heldout_episode_names else None,
            "deployment_refit": args.deployment_refit,
        }
        if args.selected_epoch == epoch:
            torch.save(checkpoint_payload, selected_path)
        if metrics["episode_macro_target_recall50"] > best:
            best = metrics["episode_macro_target_recall50"]
            torch.save(checkpoint_payload, best_path)
    if args.selected_epoch is not None:
        if not selected_path.is_file():
            raise RuntimeError(f"Selected detector epoch was not saved: {args.selected_epoch}")
        best_path = selected_path
    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    test_metrics = evaluate(model, loaders["test"], test, proprio, geometry, targets, device)
    gates = {
        "target_recall50_ge_0_90": test_metrics["episode_macro_target_recall50"] >= 0.90,
        "target_recall75_ge_0_70": test_metrics["episode_macro_target_recall75"] >= 0.70,
        "max_proposals_le_16": test_metrics["max_proposals"] <= MAX_PROPOSALS,
    }
    report = {
        **orientation_fields(),
        "status": "PASS" if all(gates.values()) else "FAIL",
        "manifest_sha256": expected,
        "oof": oof,
        "train_episodes": train_episode_names,
        "validation_episodes": validation_episode_names,
        "heldout_episodes": heldout_episode_names,
        "train_episodes_sha256": episode_sha256(train_episode_names) if train_episode_names else None,
        "validation_episodes_sha256": episode_sha256(validation_episode_names) if validation_episode_names else None,
        "heldout_episodes_sha256": episode_sha256(heldout_episode_names) if heldout_episode_names else None,
        "fold": args.fold,
        "fold_assignment_sha256": args.fold_assignment_sha256,
        "oof_plan_sha256": args.oof_plan_sha256,
        "object_name_inputs": False,
        "train_rows": len(train),
        "validation_rows": len(validation),
        "test_rows": len(test),
        "monitor_scope": "training_population_stride3" if args.deployment_refit else None,
        "monitor_rows": len(train) if args.deployment_refit else None,
        "baseline_validation": baseline,
        "history": history,
        "selected_epoch": checkpoint["epoch"],
        "test": test_metrics,
        "gates": gates,
        "deployment_refit": args.deployment_refit,
    }
    write_json_atomic(args.output_dir / "report.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
