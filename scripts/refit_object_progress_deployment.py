#!/usr/bin/env python3
"""Refit one full-data ObjectProgress deployment stack after an OOF release.

OOF checkpoints are used only to build the action-training sidecar.  This
script fits the single detector/query pair used at rollout time without using
deployment-monitor metrics to choose their epochs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import torch

from object_progress_oof import canonical_json
from object_progress_oof import episode_sha256
from object_progress_oof import sha256_file


EXPECTED_EPISODES = 1443
DETECTOR_EPOCH = 4
QUERY_EPOCH = 9


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(canonical_json(payload))
    temporary.replace(path)


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def sha256_tree(path: Path) -> str:
    digest = hashlib.sha256()
    if path.is_file():
        return sha256_file(path)
    for child in sorted(item for item in path.rglob("*") if item.is_file()):
        relative = child.relative_to(path).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(bytes.fromhex(sha256_file(child)))
    return digest.hexdigest()


def code_fingerprint(worktree: Path) -> dict[str, str]:
    commit = subprocess.check_output(
        ["git", "-C", str(worktree), "rev-parse", "HEAD"], text=True
    ).strip()
    diff = subprocess.check_output(
        ["git", "-C", str(worktree), "diff", "--binary", "--no-ext-diff"],
    )
    return {
        "commit": commit,
        "working_tree_diff_sha256": hashlib.sha256(diff).hexdigest(),
    }


def episode_set_sha256(episodes: list[str]) -> str:
    """Hash an episode set independent of source-specific ordering."""
    return episode_sha256(sorted(episodes))


def require_oof_release(oof_root: Path, approved_manifest: dict[str, Any]) -> tuple[str, list[str]]:
    plan_path = oof_root / "plan.json"
    plan = read_json(plan_path)
    episodes = list(plan.get("episodes", []))
    if len(episodes) != EXPECTED_EPISODES or len(set(episodes)) != EXPECTED_EPISODES:
        raise ValueError("OOF plan does not contain the complete approved release")
    approved_episodes = [
        str(item["episode"])
        for item in approved_manifest.get("items", [])
        if item.get("training_eligible") is True
    ]
    if len(approved_episodes) != EXPECTED_EPISODES or set(approved_episodes) != set(episodes):
        raise ValueError("OOF plan episode set differs from the approved manifest")
    if plan.get("episodes_sha256") and plan["episodes_sha256"] != episode_sha256(episodes):
        raise ValueError("OOF plan episode hash is inconsistent")
    plan_sha256 = sha256_file(plan_path)
    fold_assignment_sha256 = plan.get("fold_assignment_sha256")
    for fold in range(5):
        detector = read_json(oof_root / f"fold_{fold}" / "detector" / "report.json")
        if (
            detector.get("status") != "PASS"
            or detector.get("oof") is not True
            or detector.get("fold") != fold
            or detector.get("selected_epoch") != DETECTOR_EPOCH
            or not all(detector.get("gates", {}).values())
        ):
            raise ValueError(f"OOF detector fold {fold} is not an authenticated epoch-{DETECTOR_EPOCH} release")
        proposal = read_json(oof_root / f"fold_{fold}" / "proposals.report.json")
        if (
            proposal.get("status") != "PASS"
            or proposal.get("oof") is not True
            or proposal.get("fold") != fold
            or proposal.get("rows") != plan["folds_detail"][fold]["heldout_rows"]
            or proposal.get("episodes") != len(plan["folds_detail"][fold]["heldout_episodes"])
        ):
            raise ValueError(f"OOF proposal fold {fold} is not bound to the authenticated heldout rows")
        query_checkpoint = oof_root / f"fold_{fold}" / "query" / "selected.pt"
        if not query_checkpoint.is_file():
            raise ValueError(f"Missing OOF Query checkpoint: {query_checkpoint}")
        query = torch.load(query_checkpoint, map_location="cpu", weights_only=False)
        config = query.get("config", {})
        if (
            query.get("epoch") != QUERY_EPOCH
            or config.get("oof") is not True
            or config.get("fold") != fold
            or config.get("oof_plan_sha256") != plan_sha256
            or config.get("fold_assignment_sha256") != fold_assignment_sha256
        ):
            raise ValueError(f"OOF Query fold {fold} does not use preselected epoch {QUERY_EPOCH}")
        shard = read_json(oof_root / f"fold_{fold}" / "sidecar" / "report.json")
        if (
            shard.get("status") != "PASS"
            or shard.get("schema") != "object_progress_action_v3"
            or shard.get("oof") is not True
            or shard.get("fold") != fold
            or shard.get("episode_split") != 2
        ):
            raise ValueError(f"OOF sidecar fold {fold} is not an authenticated release")
    proposals = read_json(oof_root / "proposals_oof.report.json")
    if (
        proposals.get("status") != "PASS"
        or proposals.get("rows") != 244901
        or proposals.get("missing_rows") != 0
        or proposals.get("duplicate_rows") != 0
        or len(proposals.get("folds", [])) != 5
    ):
        raise ValueError("Merged OOF proposals are incomplete")
    sidecar = read_json(oof_root / "action_sidecar_oof" / "report.json")
    if (
        sidecar.get("status") != "PASS"
        or sidecar.get("oof") is not True
        or sidecar.get("rows") != 231914
        or len(sidecar.get("folds", [])) != 5
    ):
        raise ValueError("OOF action sidecar is not a complete authenticated release")
    return plan_sha256, episodes


def run(command: list[str], *, cwd: Path, log: Path, pythonpath: str) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = pythonpath
    with log.open("w", encoding="utf-8") as handle:
        result = subprocess.run(command, cwd=cwd, env=env, stdout=handle, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f"Deployment refit step failed ({result.returncode}): {log}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "output_root",
        "oof_root",
        "manifest",
        "canonical_root",
        "sidecar_dir",
        "annotation_approval_report",
        "libero_root",
        "libero_plus_index",
        "pi05_checkpoint",
        "python",
    ):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--workers", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = args.output_root.expanduser().resolve()
    oof_root = args.oof_root.expanduser().resolve()
    manifest = args.manifest.expanduser().resolve()
    canonical_root = args.canonical_root.expanduser().resolve()
    worktree = Path(__file__).resolve().parents[1]
    scripts = worktree / "scripts"
    python = args.python.expanduser().resolve()
    if output_root.exists():
        raise FileExistsError(f"Deployment output already exists: {output_root}")
    manifest_json = read_json(manifest)
    if len(manifest_json.get("items", [])) != EXPECTED_EPISODES:
        raise ValueError("Approved manifest does not contain 1,443 items")
    oof_plan_sha256, approved_episodes = require_oof_release(oof_root, manifest_json)
    output_root.mkdir(parents=True)
    logs = output_root / "logs"
    pythonpath = f"{worktree / 'src'}:{scripts}"
    proprio = canonical_root / "proprio_dataset.npz"
    router = canonical_root / "router_dataset.npz"
    features = canonical_root / "features_pi05"
    detector = output_root / "detector"
    proposals = output_root / "proposals.npz"
    proposal_report = output_root / "proposals.report.json"
    learned = output_root / "learned_slots"
    tracking = output_root / "tracking_features"
    causal = output_root / "causal_tracking"
    tracked = output_root / "tracked_slots"
    index = output_root / "query_index"
    query = output_root / "query"

    run(
        [
            str(python), str(scripts / "train_object_progress_proposal_detector.py"),
            "--manifest", str(manifest), "--proprio-dataset", str(proprio),
            "--router-dataset", str(router), "--output-dir", str(detector),
            "--epochs", str(DETECTOR_EPOCH), "--selected-epoch", str(DETECTOR_EPOCH),
            "--batch-size", "16", "--workers", str(args.workers), "--learning-rate", "1e-4",
            "--deployment-refit",
        ],
        cwd=worktree, log=logs / "detector.log", pythonpath=pythonpath,
    )
    run(
        [
            str(python), str(scripts / "export_object_progress_proposals.py"),
            "--manifest", str(manifest), "--proprio-dataset", str(proprio),
            "--router-dataset", str(router), "--checkpoint", str(detector / "selected.pt"),
            "--output-dataset", str(proposals), "--output-report", str(proposal_report),
        ],
        cwd=worktree, log=logs / "proposals.log", pythonpath=pythonpath,
    )
    run(
        [
            str(python), str(scripts / "extract_object_progress_visual_slots.py"),
            "--manifest", str(manifest), "--proprio-dataset", str(proprio),
            "--proposal-dataset", str(proposals), "--checkpoint", str(args.pi05_checkpoint),
            "--output-dir", str(learned), "--batch-size", "64",
        ],
        cwd=worktree, log=logs / "learned_slots.log", pythonpath=pythonpath,
    )
    run(
        [
            str(python), str(scripts / "project_object_progress_tracking_features.py"),
            "--visual-slots", str(learned / "learned_visual_slots.float16.npy"),
            "--visual-report", str(learned / "report.json"), "--proposal-dataset", str(proposals),
            "--output-dir", str(tracking),
        ],
        cwd=worktree, log=logs / "tracking_features.log", pythonpath=pythonpath,
    )
    run(
        [
            str(python), str(scripts / "run_object_progress_causal_tracking.py"),
            "--proprio-dataset", str(proprio), "--router-dataset", str(router),
            "--proposal-dataset", str(proposals),
            "--tracking-features", str(tracking / "tracking_features.float16.npy"),
            "--tracking-feature-report", str(tracking / "report.json"), "--output-dir", str(causal),
        ],
        cwd=worktree, log=logs / "causal_tracking.log", pythonpath=pythonpath,
    )
    run(
        [
            str(python), str(scripts / "build_object_progress_tracked_slot_dataset.py"),
            "--proprio-dataset", str(proprio), "--router-dataset", str(router),
            "--proposal-dataset", str(proposals), "--track-ids", str(causal / "track_ids.int32.npy"),
            "--gt-assignments", str(causal / "gt_eval_assignments.int8.npy"),
            "--output-dataset", str(tracked / "tracked_slot_dataset.npz"),
            "--output-report", str(tracked / "report.json"),
        ],
        cwd=worktree, log=logs / "tracked_slots.log", pythonpath=pythonpath,
    )
    run(
        [
            str(python), str(scripts / "build_progress_query_index.py"),
            "--sidecar-dir", str(args.sidecar_dir), "--manifest", str(manifest),
            "--libero-root", str(args.libero_root), "--proprio", str(proprio),
            "--tracked-slots", str(tracked / "tracked_slot_dataset.npz"),
            "--proposal-track-ids", str(causal / "track_ids.int32.npy"),
            "--gt-assignments", str(causal / "gt_eval_assignments.int8.npy"),
            "--output-dir", str(index),
        ],
        cwd=worktree, log=logs / "query_index.log", pythonpath=pythonpath,
    )
    run(
        [
            str(python), str(scripts / "train_object_progress.py"),
            "--sidecar-dir", str(args.sidecar_dir), "--index-dir", str(index),
            "--proprio", str(proprio), "--visual-features", str(features / "visual_features.float16.npy"),
            "--visual-features-summary", str(features / "feature_summary.json"),
            "--language-features", str(features / "language_features.float16.npy"),
            "--learned-slots", str(learned / "learned_visual_slots.float16.npy"),
            "--learned-slots-report", str(learned / "report.json"),
            "--tracked-slots", str(tracked / "tracked_slot_dataset.npz"),
            "--output-dir", str(query), "--epochs", "20", "--query-stride", "1",
            "--episodes-per-step", "4", "--learning-rate", "3e-4", "--weight-decay", "1e-4",
            "--seed", "17", "--selected-epoch", str(QUERY_EPOCH), "--device", "cuda:0",
            "--deployment-refit",
        ],
        cwd=worktree, log=logs / "query.log", pythonpath=pythonpath,
    )

    report_paths = {
        "detector_report": detector / "report.json",
        "proposal_report": proposal_report,
        "learned_slots_report": learned / "report.json",
        "tracking_report": tracking / "report.json",
        "causal_tracking_report": causal / "report.json",
        "tracked_slots_report": tracked / "report.json",
        "query_index_report": index / "report.json",
        "query_config": query / "run_config.json",
        "query_normalization": query / "normalization.json",
        "query_sources": query / "source_fingerprints.json",
    }
    for label, path in report_paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Refit did not produce {label}: {path}")
    query_checkpoint = query / "selected.pt"
    query_payload = torch.load(query_checkpoint, map_location="cpu", weights_only=False)
    expected_manifest_sha256 = str(manifest_json["manifest_sha256"])
    if (
        query_payload.get("epoch") != QUERY_EPOCH
        or not query_payload.get("deployment_refit")
        or query_payload.get("config", {}).get("deployment_refit") is not True
        or query_payload.get("config", {}).get("train_episodes") != EXPECTED_EPISODES
    ):
        raise ValueError("Deployment Query checkpoint does not bind the fixed refit contract")
    detector_payload = torch.load(detector / "selected.pt", map_location="cpu", weights_only=False)
    if (
        detector_payload.get("epoch") != DETECTOR_EPOCH
        or not detector_payload.get("deployment_refit")
        or detector_payload.get("manifest_sha256") != expected_manifest_sha256
        or detector_payload.get("train_episode_count") != EXPECTED_EPISODES
    ):
        raise ValueError("Deployment detector checkpoint does not bind the fixed refit contract")
    detector_report = read_json(report_paths["detector_report"])
    proposal_report = read_json(report_paths["proposal_report"])
    learned_report = read_json(report_paths["learned_slots_report"])
    tracked_report = read_json(report_paths["tracked_slots_report"])
    query_index_report = read_json(report_paths["query_index_report"])
    query_config = read_json(report_paths["query_config"])
    if (
        detector_report.get("status") != "PASS"
        or detector_report.get("deployment_refit") is not True
        or len(detector_report.get("train_episodes", [])) != EXPECTED_EPISODES
        or detector_report.get("monitor_scope") != "training_population_stride3"
        or detector_report.get("monitor_rows") != detector_report.get("train_rows")
        or detector_report.get("validation_rows") != detector_report.get("train_rows")
        or detector_report.get("test_rows") != detector_report.get("train_rows")
    ):
        raise ValueError("Deployment detector report is not a complete full-data release")
    detector_episode_set = detector_report.get("train_episodes", [])
    if episode_set_sha256(detector_episode_set) != episode_set_sha256(approved_episodes):
        raise ValueError("Deployment detector episode set differs from the approved release")
    if (
        proposal_report.get("status") != "PASS"
        or proposal_report.get("oof") is not False
        or proposal_report.get("episodes") != EXPECTED_EPISODES
        or proposal_report.get("rows") != 244901
    ):
        raise ValueError("Deployment proposal report is not a complete full-data release")
    for label, report in (
        ("learned slots", learned_report),
        ("tracked slots", tracked_report),
        ("query index", query_index_report),
    ):
        if report.get("status") not in ("PASS", "RELEASED"):
            raise ValueError(f"Deployment {label} report is not released")
    if query_config.get("deployment_refit") is not True or query_config.get("train_episodes") != EXPECTED_EPISODES:
        raise ValueError("Deployment Query config does not cover all approved episodes")
    query_episode_names = query_config.get("train_episode_names")
    if not isinstance(query_episode_names, list) or len(query_episode_names) != EXPECTED_EPISODES:
        raise ValueError("Deployment Query config does not record all refit episode identities")
    if episode_set_sha256(query_episode_names) != episode_set_sha256(approved_episodes):
        raise ValueError("Deployment Query episode set differs from the approved release")
    asset_paths = {
        "router_dataset": router,
        "visual_features": features / "visual_features.float16.npy",
        "visual_features_summary": features / "feature_summary.json",
        "learned_visual_slots": learned / "learned_visual_slots.float16.npy",
        "tracking_features": tracking / "tracking_features.float16.npy",
        "causal_tracking": causal,
        "tracked_slot_dataset": tracked / "tracked_slot_dataset.npz",
        "query_index": index,
        "canonical_sidecar": args.sidecar_dir,
    }
    for label, path in asset_paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing deployment asset {label}: {path}")
    code = code_fingerprint(worktree)
    deployment_manifest = {
        "schema": "object_progress_deployment_refit_v1",
        "status": "PASS",
        "manifest_sha256": manifest_json.get("manifest_sha256") or hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "manifest_file_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "oof_plan_sha256": oof_plan_sha256,
        "approved_episode_count": len(approved_episodes),
        "approved_episode_set_sha256": episode_set_sha256(approved_episodes),
        "deployment_query_episode_set_sha256": episode_set_sha256(query_episode_names),
        "preselected_epochs": {"detector": DETECTOR_EPOCH, "query": QUERY_EPOCH},
        "code": code,
        "refit_config": {
            "detector_epochs": DETECTOR_EPOCH,
            "query_epochs": 20,
            "detector_selected_epoch": DETECTOR_EPOCH,
            "query_selected_epoch": QUERY_EPOCH,
            "query_seed": 17,
            "query_stride": 1,
            "workers": args.workers,
        },
        "assets": {
            "detector_checkpoint": str(detector / "selected.pt"),
            "proposal_dataset": str(proposals),
            "query_checkpoint": str(query_checkpoint),
            "language_features": str(features / "language_features.float16.npy"),
            "proprio_dataset": str(proprio),
            "proposal_code_dir": str(scripts),
            **{label: str(path) for label, path in report_paths.items()},
            "sidecar_dir": str(args.sidecar_dir),
            "annotation_approval_report": str(args.annotation_approval_report),
            "libero_plus_index": str(args.libero_plus_index),
            **{label: str(path) for label, path in asset_paths.items()},
        },
        "sha256": {
            "detector_checkpoint": sha256_file(detector / "selected.pt"),
            "proposal_dataset": sha256_file(proposals),
            "query_checkpoint": sha256_file(query_checkpoint),
            "language_features": sha256_file(features / "language_features.float16.npy"),
            "proprio_dataset": sha256_file(proprio),
            **{label: sha256_file(path) for label, path in report_paths.items()},
            "sidecar_report": sha256_file(args.sidecar_dir / "report.json"),
            "annotation_approval_report": sha256_file(args.annotation_approval_report),
            "libero_plus_index": sha256_file(args.libero_plus_index),
            **{label: sha256_tree(path) for label, path in asset_paths.items()},
        },
    }
    write_json(output_root / "deployment_manifest.json", deployment_manifest)
    print(json.dumps(deployment_manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
