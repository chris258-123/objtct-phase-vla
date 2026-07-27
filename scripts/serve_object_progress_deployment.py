#!/usr/bin/env python3
"""Serve a deployment-refit policy using one authenticated asset manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from openpi_client import deployment_provenance


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_tree(path: Path) -> str:
    """Hash a checkpoint tree with stable relative-path framing."""

    if path.is_file():
        return sha256_file(path)
    digest = hashlib.sha256()
    for child in sorted(item for item in path.rglob("*") if item.is_file()):
        relative = child.relative_to(path).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(bytes.fromhex(sha256_file(child)))
    return digest.hexdigest()


def _git_output(worktree: Path, *arguments: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(worktree), *arguments])


def code_fingerprint(worktree: Path) -> dict[str, object]:
    """Return the same mutable-worktree fingerprint emitted by the refit driver."""

    status = _git_output(worktree, "status", "--porcelain=v1", "-z", "--untracked-files=all")
    tracked_diff = _git_output(worktree, "diff", "HEAD", "--binary", "--no-ext-diff")
    untracked = [
        Path(path.decode("utf-8"))
        for path in _git_output(worktree, "ls-files", "--others", "--exclude-standard", "-z").split(b"\0")
        if path
    ]
    return {
        "commit": _git_output(worktree, "rev-parse", "HEAD").decode().strip(),
        "status_porcelain_v1_sha256": hashlib.sha256(status).hexdigest(),
        "tracked_diff_sha256": hashlib.sha256(tracked_diff).hexdigest(),
        "untracked_files_sha256": {
            path.as_posix(): sha256_file(worktree / path) for path in sorted(untracked)
        },
    }


def _resolved_file(path: str | Path, label: str) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} does not exist: {resolved}")
    return resolved


def _resolved_dir(path: str | Path, label: str) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"{label} does not exist: {resolved}")
    return resolved


def action_checkpoint_keys(manifest: dict[str, object]) -> tuple[str, str, str]:
    if manifest.get("schema") == "object_progress_deployment_refit_v1" and manifest.get("status") == "PASS":
        return (
            "formal_action_checkpoint",
            "formal_action_checkpoint_tree_sha256",
            "formal_action_checkpoint_metadata",
        )
    if (
        manifest.get("schema") == "object_progress_milestone_refit_v1"
        and manifest.get("status") == "EXPLORATORY_PASS"
        and manifest.get("release_scope") == "milestone_exploratory"
    ):
        return (
            "milestone_action_checkpoint",
            "milestone_action_checkpoint_tree_sha256",
            "milestone_action_checkpoint_metadata",
        )
    raise ValueError("Deployment manifest is not an authenticated release")


def validate_manifest_bindings(
    manifest: dict[str, object],
    assets: dict[str, object],
    hashes: dict[str, object],
    *,
    checkpoint_dir: Path,
    torch_python: Path,
    torch_worker: Path,
    worker_dir: Path,
    base_config: str,
    current_python: Path | None = None,
) -> None:
    """Reject any runtime or artifact that is not the released refit identity."""

    checkpoint_asset, checkpoint_tree_hash, checkpoint_metadata_hash = action_checkpoint_keys(manifest)
    expected_checkpoint = _resolved_dir(str(assets[checkpoint_asset]), "Action checkpoint")
    requested_checkpoint = _resolved_dir(checkpoint_dir, "Requested action checkpoint")
    if requested_checkpoint != expected_checkpoint:
        raise ValueError(
            f"--checkpoint-dir differs from the manifest {checkpoint_asset}: "
            f"{requested_checkpoint} != {expected_checkpoint}"
        )
    if hashes.get(checkpoint_tree_hash) != sha256_tree(expected_checkpoint):
        raise ValueError("Action checkpoint tree hash mismatch")
    metadata_path = expected_checkpoint / "_CHECKPOINT_METADATA"
    if hashes.get(checkpoint_metadata_hash) != sha256_file(metadata_path):
        raise ValueError("Action checkpoint metadata hash mismatch")

    expected_worker = _resolved_file(str(assets["torch_worker"]), "Manifest Torch worker")
    requested_worker = _resolved_file(torch_worker, "Requested Torch worker")
    if requested_worker != expected_worker:
        raise ValueError(
            "--torch-worker differs from the manifest Torch worker: "
            f"{requested_worker} != {expected_worker}"
        )
    if hashes.get("torch_worker") != sha256_file(expected_worker):
        raise ValueError("Torch worker hash mismatch")
    proposal_code_dir = _resolved_dir(str(assets["proposal_code_dir"]), "Proposal code directory")
    try:
        expected_worker.relative_to(proposal_code_dir)
    except ValueError as error:
        raise ValueError("Manifest Torch worker is outside the authenticated proposal code directory") from error
    expected_worker_dir = Path(str(assets["worker_dir"])).expanduser().resolve()
    if Path(worker_dir).expanduser().resolve() != expected_worker_dir:
        raise ValueError("--worker-dir differs from the manifest worker directory")

    runtime = manifest.get("runtime_preflight")
    if not isinstance(runtime, dict):
        raise ValueError("Deployment manifest lacks runtime preflight provenance")
    torch_runtime = runtime.get("torch")
    jax_runtime = runtime.get("jax")
    if not isinstance(torch_runtime, dict) or not isinstance(jax_runtime, dict):
        raise ValueError("Deployment manifest runtime preflight is incomplete")
    requested_torch_python = _resolved_file(torch_python, "Requested Torch Python")
    expected_torch_python = _resolved_file(str(torch_runtime.get("executable", "")), "Manifest Torch Python")
    if requested_torch_python != expected_torch_python:
        raise ValueError("--torch-python differs from the manifest Torch runtime")
    if torch_runtime.get("executable_sha256") != sha256_file(expected_torch_python):
        raise ValueError("Torch runtime executable hash mismatch")
    current_python = _resolved_file(current_python or sys.executable, "Current JAX/OpenPI Python")
    expected_jax_python = _resolved_file(str(jax_runtime.get("executable", "")), "Manifest JAX Python")
    if current_python != expected_jax_python:
        raise ValueError("Current server interpreter differs from the manifest JAX runtime")
    if jax_runtime.get("executable_sha256") != sha256_file(expected_jax_python):
        raise ValueError("JAX runtime executable hash mismatch")

    expected_base_config = manifest.get("serve_base_config")
    if not isinstance(expected_base_config, str) or base_config != expected_base_config:
        raise ValueError("--base-config differs from the released deployment config")

    expected_code = manifest.get("code")
    if not isinstance(expected_code, dict) or expected_code.get("postflight_verified") is not True:
        raise ValueError("Deployment code provenance is not postflight verified")
    allowed_dirty = expected_code.get("allowed_dirty_files_sha256")
    lockfile = proposal_code_dir.parent / "uv.lock"
    if allowed_dirty != {"uv.lock": sha256_file(lockfile)}:
        raise ValueError("Deployment uv.lock provenance differs from the authenticated manifest")
    actual_code = code_fingerprint(proposal_code_dir.parent)
    expected_code = {
        key: expected_code[key]
        for key in ("commit", "status_porcelain_v1_sha256", "tracked_diff_sha256", "untracked_files_sha256")
        if key in expected_code
    }
    if actual_code != expected_code:
        raise ValueError("Deployment code worktree differs from the authenticated manifest")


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
    checkpoint_asset, _, _ = action_checkpoint_keys(manifest)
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
        checkpoint_asset,
        "torch_worker",
        "worker_dir",
        "proprio_dataset",
    }
    missing = sorted(required - set(assets))
    if missing:
        raise ValueError(f"Deployment manifest missing assets: {missing}")
    for name in required - {"proposal_code_dir", checkpoint_asset, "worker_dir"}:
        path = Path(assets[name]).expanduser().resolve()
        if not path.is_file() or hashes.get(name) != sha256_file(path):
            raise ValueError(f"Deployment asset hash mismatch: {name}")
    validate_manifest_bindings(
        manifest,
        assets,
        hashes,
        checkpoint_dir=args.checkpoint_dir,
        torch_python=args.torch_python,
        torch_worker=args.torch_worker,
        worker_dir=args.worker_dir,
        base_config=args.base_config,
    )
    release_identity = deployment_provenance.deployment_identity(manifest_path)

    from serve_object_progress_online import main as serve_main  # noqa: PLC0415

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
            deployment_identity=release_identity,
            deployment_manifest=manifest_path,
            skip_provenance_checks=False,
        )
    )


if __name__ == "__main__":
    main()
