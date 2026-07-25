"""Run the authenticated five-fold object-progress OOF release pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Sequence

from object_progress_oof import build_plan
from object_progress_oof import build_fold_index
from object_progress_oof import canonical_json
from object_progress_oof import episode_sha256
from object_progress_oof import merge_proposals
from object_progress_oof import merge_sidecars
from object_progress_oof import sha256_file
from object_progress_oof import write_episode_list


def _json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(canonical_json(payload))
    temporary.replace(path)


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _run(
    *,
    name: str,
    command: Sequence[str],
    log_dir: Path,
    env: dict[str, str] | None = None,
) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{name}.log"
    print(f"[OOF] start {name}: {' '.join(command)}", flush=True)
    process_env = os.environ.copy()
    if env:
        process_env.update(env)
    with log_path.open("w", encoding="utf-8") as handle:
        result = subprocess.run(
            list(command),
            cwd=Path(__file__).resolve().parents[1],
            env=process_env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if result.returncode:
        raise RuntimeError(f"OOF step {name} failed with exit code {result.returncode}; see {log_path}")
    print(f"[OOF] complete {name}", flush=True)


def _run_parallel(
    specs: list[tuple[str, Sequence[str], str]],
    *,
    log_dir: Path,
    cwd: Path,
    pythonpath: str,
) -> None:
    pending = list(specs)
    while pending:
        batch = []
        used_devices = set()
        for spec in pending:
            if spec[2] in used_devices:
                continue
            batch.append(spec)
            used_devices.add(spec[2])
        pending = [spec for spec in pending if spec not in batch]
        processes = []
        handles = []
        for name, command, device in batch:
            log_path = log_dir / f"{name}.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            handle = log_path.open("w", encoding="utf-8")
            process_env = os.environ.copy()
            process_env["PYTHONPATH"] = pythonpath
            process_env["CUDA_VISIBLE_DEVICES"] = device
            processes.append(
                (name, subprocess.Popen(list(command), cwd=cwd, env=process_env, stdout=handle, stderr=subprocess.STDOUT))
            )
            handles.append(handle)
            print(f"[OOF] start {name} on cuda:{device}", flush=True)
        failures = []
        for name, process in processes:
            returncode = process.wait()
            print(f"[OOF] complete {name} ({returncode})", flush=True)
            if returncode:
                failures.append((name, returncode))
        for handle in handles:
            handle.close()
        if failures:
            raise RuntimeError(f"OOF parallel steps failed: {failures}")


def _all_episode_list(plan: dict, path: Path) -> None:
    write_episode_list(path, list(plan["episodes"]))


def _bind_merged_sidecar(
    sidecar_dir: Path,
    *,
    canonical_sidecar: Path,
    query_index: Path,
    proprio: Path,
    visual_features: Path,
    visual_summary: Path,
    language_features: Path,
    learned_slots: Path,
    learned_slots_report: Path,
    tracked_slots: Path,
    query_checkpoints: list[Path],
) -> None:
    report_path = sidecar_dir / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    source_fingerprints = {
        "index_report": sha256_file(query_index / "report.json"),
        "language_features": sha256_file(language_features),
        "learned_slots": sha256_file(learned_slots),
        "learned_slots_report": sha256_file(learned_slots_report),
        "proprio": sha256_file(proprio),
        "sidecar_report": sha256_file(canonical_sidecar / "report.json"),
        "tracked_slots": sha256_file(tracked_slots),
        "visual_features": sha256_file(visual_features),
        "visual_features_summary": sha256_file(visual_summary),
    }
    checkpoint_hashes = [sha256_file(path) for path in query_checkpoints]
    report.update(
        {
            "source_fingerprints": source_fingerprints,
            "checkpoint_source_fingerprints": source_fingerprints,
            "progress_query_index_report_sha256": source_fingerprints["index_report"],
            "progress_checkpoint_sha256": _sha256_bytes(canonical_json(sorted(checkpoint_hashes))),
            "oof_asset_fingerprints": {
                "query_checkpoints": checkpoint_hashes,
                "learned_slots": source_fingerprints["learned_slots"],
                "tracked_slots": source_fingerprints["tracked_slots"],
                "query_index": source_fingerprints["index_report"],
            },
        }
    )
    _json(report_path, report)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--canonical-root", type=Path, required=True)
    parser.add_argument("--sidecar-dir", type=Path, required=True)
    parser.add_argument("--annotation-approval-report", type=Path, required=True)
    parser.add_argument("--libero-root", type=Path, required=True)
    parser.add_argument("--libero-plus-index", type=Path, required=True)
    parser.add_argument("--pi05-checkpoint", type=Path, required=True)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--devices", default="0,1")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--start-stage", choices=("all", "plan", "detectors", "perception", "query", "sidecars"), default="all")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    output_root = args.output_root.expanduser().resolve()
    canonical_root = args.canonical_root.expanduser().resolve()
    worktree = Path(__file__).resolve().parents[1]
    scripts = worktree / "scripts"
    pythonpath = f"{worktree / 'src'}:{scripts}"
    devices = [value.strip() for value in args.devices.split(",") if value.strip()]
    if len(devices) < 2:
        raise ValueError("OOF pipeline requires two visible GPU IDs")
    if args.start_stage == "all" and output_root.exists():
        raise FileExistsError(f"OOF output root already exists: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    stage_rank = {"plan": 0, "detectors": 1, "perception": 2, "query": 3, "sidecars": 4}
    start_rank = 0 if args.start_stage == "all" else stage_rank[args.start_stage]
    # ``all`` runs the complete pipeline; named stages are isolated so each
    # downstream artifact can be validated before the next stage starts.
    enabled = lambda stage: start_rank == 0 or stage_rank[stage] == start_rank
    plan_path = output_root / "plan.json"
    if enabled("plan"):
        plan = build_plan(
            args.manifest,
            plan_path,
            index_artifact=canonical_root / "progress_query_index_v2" / "report.json",
            proprio_path=canonical_root / "proprio_dataset.npz",
            seed=17,
            folds=5,
            expected_episode_count=1443,
        )
        for fold, detail in enumerate(plan["folds_detail"]):
            fold_root = output_root / f"fold_{fold}"
            for label, key in (("train", "train"), ("validation", "inner_validation"), ("heldout", "heldout")):
                write_episode_list(fold_root / f"{label}_episodes.json", detail[f"{key}_episodes"])
    else:
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
    plan_sha256 = sha256_file(plan_path)
    fold_hash = str(plan["fold_assignment_sha256"])
    manifest = args.manifest.expanduser().resolve()
    proprio = canonical_root / "proprio_dataset.npz"
    router = canonical_root / "router_dataset.npz"
    canonical_proposals = canonical_root / "proposals.npz"
    logs = output_root / "logs"

    if enabled("detectors"):
        specs = []
        for fold in range(5):
            fold_root = output_root / f"fold_{fold}"
            if (fold_root / "detector" / "selected.pt").is_file():
                print(f"[OOF] skip detector_fold_{fold}: selected checkpoint exists", flush=True)
                continue
            specs.append(
                (
                    f"detector_fold_{fold}",
                    [
                        str(args.python), str(scripts / "train_object_progress_proposal_detector.py"),
                        "--manifest", str(manifest), "--proprio-dataset", str(proprio),
                        "--router-dataset", str(router), "--output-dir", str(fold_root / "detector"),
                        "--epochs", "4", "--batch-size", "16", "--workers", str(args.workers),
                        "--learning-rate", "1e-4", "--train-episodes", str(fold_root / "train_episodes.json"),
                        "--validation-episodes", str(fold_root / "validation_episodes.json"),
                        "--heldout-episodes", str(fold_root / "heldout_episodes.json"),
                        "--fold", str(fold), "--fold-assignment-sha256", fold_hash,
                        "--oof-plan-sha256", plan_sha256, "--selected-epoch", "4",
                    ], devices[fold % 2],
                )
            )
        _run_parallel(specs, log_dir=logs, cwd=worktree, pythonpath=pythonpath)
        specs = []
        for fold in range(5):
            fold_root = output_root / f"fold_{fold}"
            if (fold_root / "proposals.npz").is_file() and (fold_root / "proposals.report.json").is_file():
                print(f"[OOF] skip proposals_fold_{fold}: released shard exists", flush=True)
                continue
            specs.append(
                (
                    f"proposals_fold_{fold}",
                    [
                        str(args.python), str(scripts / "export_object_progress_proposals.py"),
                        "--manifest", str(manifest), "--proprio-dataset", str(proprio),
                        "--router-dataset", str(router), "--checkpoint", str(fold_root / "detector" / "selected.pt"),
                        "--output-dataset", str(fold_root / "proposals.npz"),
                        "--output-report", str(fold_root / "proposals.report.json"),
                        "--episode-list", str(fold_root / "heldout_episodes.json"), "--fold", str(fold),
                        "--fold-assignment-sha256", fold_hash, "--oof-plan-sha256", plan_sha256,
                    ], devices[fold % 2],
                )
            )
        _run_parallel(specs, log_dir=logs, cwd=worktree, pythonpath=pythonpath)
        shards = {str(fold): str(output_root / f"fold_{fold}" / "proposals.npz") for fold in range(5)}
        _json(output_root / "proposal_shards.json", shards)
        merge_proposals(
            plan_path,
            proprio_path=proprio,
            reference_path=canonical_proposals,
            shards_manifest=output_root / "proposal_shards.json",
            output_path=output_root / "proposals_oof.npz",
            report_path=output_root / "proposals_oof.report.json",
        )

    oof_proposals = output_root / "proposals_oof.npz"
    learned_slots = output_root / "learned_slots" / "learned_visual_slots.float16.npy"
    learned_slots_report = output_root / "learned_slots" / "report.json"
    tracking_features = output_root / "tracking_features" / "tracking_features.float16.npy"
    tracking_report = output_root / "tracking_features" / "report.json"
    causal_tracking = output_root / "causal_tracking"
    tracked_slots = output_root / "tracked_slots" / "tracked_slot_dataset.npz"
    tracked_report = output_root / "tracked_slots" / "report.json"
    query_index = output_root / "query_index_oof"
    if enabled("perception"):
        _run(
            name="learned_slots",
            command=[
                str(args.python), str(scripts / "extract_object_progress_visual_slots.py"),
                "--manifest", str(manifest), "--proprio-dataset", str(proprio),
                "--proposal-dataset", str(oof_proposals), "--checkpoint", str(args.pi05_checkpoint),
                "--output-dir", str(output_root / "learned_slots"), "--batch-size", "64",
            ], log_dir=logs, env={"PYTHONPATH": pythonpath, "CUDA_VISIBLE_DEVICES": devices[0]},
        )
        _run(
            name="tracking_features",
            command=[
                str(args.python), str(scripts / "project_object_progress_tracking_features.py"),
                "--visual-slots", str(learned_slots), "--visual-report", str(learned_slots_report),
                "--proposal-dataset", str(oof_proposals), "--output-dir", str(output_root / "tracking_features"),
            ], log_dir=logs, env={"PYTHONPATH": pythonpath},
        )
        _run(
            name="causal_tracking",
            command=[
                str(args.python), str(scripts / "run_object_progress_causal_tracking.py"),
                "--proprio-dataset", str(proprio), "--router-dataset", str(router),
                "--proposal-dataset", str(oof_proposals), "--tracking-features", str(tracking_features),
                "--tracking-feature-report", str(tracking_report), "--output-dir", str(causal_tracking),
            ], log_dir=logs, env={"PYTHONPATH": pythonpath},
        )
        _run(
            name="tracked_slots",
            command=[
                str(args.python), str(scripts / "build_object_progress_tracked_slot_dataset.py"),
                "--proprio-dataset", str(proprio), "--router-dataset", str(router),
                "--proposal-dataset", str(oof_proposals), "--track-ids", str(causal_tracking / "track_ids.int32.npy"),
                "--gt-assignments", str(causal_tracking / "gt_eval_assignments.int8.npy"),
                "--output-dataset", str(tracked_slots), "--output-report", str(tracked_report),
            ], log_dir=logs, env={"PYTHONPATH": pythonpath},
        )
        _run(
            name="query_index_oof",
            command=[
                str(args.python), str(scripts / "build_progress_query_index.py"),
                "--sidecar-dir", str(args.sidecar_dir), "--manifest", str(manifest),
                "--libero-root", str(args.libero_root), "--proprio", str(proprio),
                "--tracked-slots", str(tracked_slots), "--proposal-track-ids", str(causal_tracking / "track_ids.int32.npy"),
                "--gt-assignments", str(causal_tracking / "gt_eval_assignments.int8.npy"),
                "--output-dir", str(query_index),
            ], log_dir=logs, env={"PYTHONPATH": pythonpath},
        )
        for fold in range(5):
            build_fold_index(
                plan_path,
                base_index_dir=query_index,
                proprio_path=proprio,
                fold=fold,
                output_dir=output_root / f"fold_{fold}" / "query_index",
            )

    visual_features = canonical_root / "features_pi05" / "visual_features.float16.npy"
    visual_summary = canonical_root / "features_pi05" / "feature_summary.json"
    language_features = canonical_root / "features_pi05" / "language_features.float16.npy"
    if enabled("query"):
        specs = []
        for fold in range(5):
            fold_root = output_root / f"fold_{fold}"
            if (fold_root / "query" / "selected.pt").is_file():
                print(f"[OOF] skip query_fold_{fold}: selected checkpoint exists", flush=True)
                continue
            specs.append(
                (
                    f"query_fold_{fold}",
                    [
                        str(args.python), str(scripts / "train_object_progress.py"),
                        "--sidecar-dir", str(args.sidecar_dir), "--index-dir", str(fold_root / "query_index"),
                        "--proprio", str(proprio), "--visual-features", str(visual_features),
                        "--visual-features-summary", str(visual_summary), "--language-features", str(language_features),
                        "--learned-slots", str(learned_slots), "--learned-slots-report", str(learned_slots_report),
                        "--tracked-slots", str(tracked_slots), "--output-dir", str(fold_root / "query"),
                        "--epochs", "20", "--query-stride", "1", "--episodes-per-step", "4",
                        "--learning-rate", "3e-4", "--weight-decay", "1e-4", "--seed", "17",
                        "--train-episodes", str(fold_root / "train_episodes.json"),
                        "--validation-episodes", str(fold_root / "validation_episodes.json"),
                        "--heldout-episodes", str(fold_root / "heldout_episodes.json"),
                        "--fold", str(fold), "--fold-assignment-sha256", fold_hash,
                        "--oof-plan-sha256", plan_sha256, "--selected-epoch", "9", "--device", "cuda:0",
                    ], devices[fold % 2],
                )
            )
        _run_parallel(specs, log_dir=logs, cwd=worktree, pythonpath=pythonpath)

    if enabled("sidecars"):
        specs = []
        for fold in range(5):
            fold_root = output_root / f"fold_{fold}"
            if (fold_root / "sidecar" / "report.json").is_file():
                print(f"[OOF] skip sidecar_fold_{fold}: released shard exists", flush=True)
                continue
            specs.append(
                (
                    f"sidecar_fold_{fold}",
                    [
                        str(args.python), str(scripts / "export_object_progress_action_sidecar.py"),
                        "--sidecar-dir", str(args.sidecar_dir), "--index-dir", str(fold_root / "query_index"),
                        "--proprio", str(proprio), "--visual-features", str(visual_features),
                        "--visual-features-summary", str(visual_summary), "--language-features", str(language_features),
                        "--learned-slots", str(learned_slots), "--learned-slots-report", str(learned_slots_report),
                        "--tracked-slots", str(tracked_slots), "--checkpoint", str(fold_root / "query" / "selected.pt"),
                        "--serialization-normalization",
                        str(canonical_root / "action_sidecar_stride1_seed17_v2" / "normalization.json"),
                        "--annotation-approval-report", str(args.annotation_approval_report),
                        "--libero-plus-index", str(args.libero_plus_index), "--output-dir", str(fold_root / "sidecar"),
                        "--query-stride", "1", "--episode-split", "2", "--fold", str(fold),
                        "--fold-assignment-sha256", fold_hash, "--oof-plan-sha256", plan_sha256,
                        "--device", "cuda:0",
                    ], devices[fold % 2],
                )
            )
        _run_parallel(specs, log_dir=logs, cwd=worktree, pythonpath=pythonpath)
        sidecar_shards = {str(fold): str(output_root / f"fold_{fold}" / "sidecar") for fold in range(5)}
        _json(output_root / "sidecar_shards.json", sidecar_shards)
        merged_sidecar = output_root / "action_sidecar_oof"
        merge_sidecars(
            plan_path,
            reference_dir=canonical_root / "action_sidecar_stride1_seed17_v2",
            shards_manifest=output_root / "sidecar_shards.json",
            output_dir=merged_sidecar,
        )
        _bind_merged_sidecar(
            merged_sidecar,
            canonical_sidecar=args.sidecar_dir,
            query_index=query_index,
            proprio=proprio,
            visual_features=visual_features,
            visual_summary=visual_summary,
            language_features=language_features,
            learned_slots=learned_slots,
            learned_slots_report=learned_slots_report,
            tracked_slots=tracked_slots,
            query_checkpoints=[output_root / f"fold_{fold}" / "query" / "selected.pt" for fold in range(5)],
        )
    print(json.dumps({"status": "PASS", "output_root": str(output_root), "plan_sha256": plan_sha256}, indent=2))


if __name__ == "__main__":
    main()
