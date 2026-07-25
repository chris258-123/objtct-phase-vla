#!/usr/bin/env python3
"""Serve a deployment-refit policy using one authenticated asset manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from serve_object_progress_online import main as serve_main


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deployment-manifest", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--torch-python", type=Path, required=True)
    parser.add_argument("--torch-worker", type=Path, required=True)
    parser.add_argument("--worker-dir", type=Path, required=True)
    parser.add_argument("--base-config", default="pi05_libero")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--torch-device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest_path = args.deployment_manifest.expanduser().resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "object_progress_deployment_refit_v1" or manifest.get("status") != "PASS":
        raise ValueError("Deployment manifest is not a released refit manifest")
    assets = manifest.get("assets", {})
    hashes = manifest.get("sha256", {})
    required = {
        "query_checkpoint",
        "detector_checkpoint",
        "language_features",
        "query_normalization",
        "query_config",
        "query_sources",
        "proposal_report",
        "learned_slots_report",
        "proposal_code_dir",
        "proprio_dataset",
    }
    missing = sorted(required - set(assets))
    if missing:
        raise ValueError(f"Deployment manifest missing assets: {missing}")
    for name in required - {"proposal_code_dir"}:
        path = Path(assets[name]).expanduser().resolve()
        if not path.is_file() or hashes.get(name) != sha256_file(path):
            raise ValueError(f"Deployment asset hash mismatch: {name}")
    current_commit = subprocess.check_output(
        ["git", "-C", assets["proposal_code_dir"], "rev-parse", "HEAD"], text=True
    ).strip()
    if current_commit != manifest.get("code", {}).get("commit"):
        raise ValueError("Deployment code commit differs from the authenticated manifest")

    serve_main(
        argparse.Namespace(
            checkpoint_dir=args.checkpoint_dir,
            base_config=args.base_config,
            host=args.host,
            port=args.port,
            torch_python=args.torch_python,
            torch_worker=args.torch_worker,
            worker_dir=args.worker_dir,
            progress_checkpoint=Path(assets["query_checkpoint"]),
            progress_checkpoint_sha256=hashes["query_checkpoint"],
            detector_checkpoint=Path(assets["detector_checkpoint"]),
            detector_checkpoint_sha256=hashes["detector_checkpoint"],
            language_features=Path(assets["language_features"]),
            language_features_sha256=hashes["language_features"],
            normalization_json=Path(assets["query_normalization"]),
            normalization_sha256=hashes["query_normalization"],
            progress_config_json=Path(assets["query_config"]),
            progress_config_sha256=hashes["query_config"],
            source_fingerprints_json=Path(assets["query_sources"]),
            source_fingerprints_sha256=hashes["query_sources"],
            proposal_report=Path(assets["proposal_report"]),
            proposal_report_sha256=hashes["proposal_report"],
            learned_slots_report=Path(assets["learned_slots_report"]),
            learned_slots_report_sha256=hashes["learned_slots_report"],
            manifest_sha256=manifest["manifest_sha256"],
            proposal_code_dir=Path(assets["proposal_code_dir"]),
            proprio_dataset=Path(assets["proprio_dataset"]),
            torch_device=args.torch_device,
        )
    )


if __name__ == "__main__":
    main()
