#!/usr/bin/env python3
"""Check the local paths required by the Object-Progress 35k launchers."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def require(name: str, kind: str) -> tuple[str, Path]:
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"Missing {name}; set it in configs/object_progress.env")
    path = Path(value).expanduser()
    valid = path.is_dir() if kind == "dir" else path.is_file()
    if not valid:
        raise SystemExit(f"{name} must be an existing {kind}: {path}")
    return name, path.resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("train", "serve", "rollout"), required=True)
    args = parser.parse_args()

    requirements: list[tuple[str, str]] = [
        ("PROJECT_ROOT", "dir"),
        ("JAX_PYTHON", "file"),
        ("TORCH_PYTHON", "file"),
        ("OBJECT_PROGRESS_CHECKPOINT", "dir"),
        ("OBJECT_PROGRESS_DEPLOYMENT", "dir"),
        ("OBJECT_PROGRESS_CANONICAL_ROOT", "dir"),
    ]
    if args.mode == "train":
        requirements.extend(
            (
                ("PI05_LIBERO_CHECKPOINT", "dir"),
                ("LIBERO_PLUS_ROOT", "dir"),
                ("LIBERO_PLUS_INDEX", "file"),
                ("OBJECT_PROGRESS_ACTION_SIDECAR", "dir"),
                ("OBJECT_PROGRESS_ANNOTATION_REPORT", "file"),
                ("OBJECT_PROGRESS_QUERY_INDEX_REPORT", "file"),
            )
        )
    if args.mode == "rollout":
        requirements.extend((("LIBERO_ROOT", "dir"), ("RUN_ROOT", "dir")))

    print(f"Object-Progress setup: {args.mode}")
    for name, path in (require(name, kind) for name, kind in requirements):
        print(f"OK  {name}={path}")

    deployment = Path(os.environ["OBJECT_PROGRESS_DEPLOYMENT"])
    required_release_files = (
        deployment / "deployment_manifest.json",
        deployment / "query" / "selected.pt",
        deployment / "query" / "normalization.json",
        deployment / "query" / "run_config.json",
        deployment / "query" / "source_fingerprints.json",
        deployment / "detector" / "selected.pt",
        deployment / "proposals.report.json",
        deployment / "learned_slots" / "report.json",
        Path(os.environ["OBJECT_PROGRESS_CANONICAL_ROOT"]) / "features_pi05" / "language_features.float16.npy",
        Path(os.environ["OBJECT_PROGRESS_CANONICAL_ROOT"]) / "proprio_dataset.npz",
    )
    missing = [str(path) for path in required_release_files if not path.is_file()]
    if missing:
        raise SystemExit("Missing deployment files:\n" + "\n".join(missing))
    print("OK  release deployment files")


if __name__ == "__main__":
    main()
