#!/usr/bin/env python3
"""Refit one full-data ObjectProgress deployment stack after an OOF release.

OOF checkpoints are used only to build the action-training sidecar.  This
script fits the single detector/query pair used at rollout time without using
deployment-monitor metrics to choose their epochs.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
from typing import Any

from object_progress_oof import canonical_json
from object_progress_oof import episode_sha256
from object_progress_oof import sha256_file

EXPECTED_EPISODES = 1443
DETECTOR_EPOCH = 4
QUERY_EPOCH = 9
FORMAL_CONFIG = "object_phase_pi05_libero_matched_flow"
FORMAL_EXP_NAME = "oof_full35k_seed42_v1"
FORMAL_STEPS = 35_000
FORMAL_EVIDENCE_SCHEMA = "openpi.stage1-training-evidence-v2"
ORBAX_STEP_METADATA = "_CHECKPOINT_METADATA"
ORBAX_ITEM_METADATA = "_METADATA"
SERVE_BASE_CONFIG = "pi05_libero"
DEPLOYMENT_ALLOWED_DIRTY_FILE = "uv.lock"
DEPLOYMENT_ALLOWED_DIRTY_SHA256 = "4f70e5e921c973ca3160c769fce446ebe9ddd3d5497bc0bcfe7978fa74ac246c"
RUNTIME_STAGE_MAP = {
    "detector": "torch",
    "proposals": "torch",
    "visual_slots": "jax",
    "tracking_features": "torch",
    "causal_tracking": "torch",
    "tracked_slots": "torch",
    "query_index": "torch",
    "query_train": "torch",
}

TORCH_PREFLIGHT = r"""
import importlib.metadata
import json
import sys

import torch
import torchvision
from torchvision.ops import nms

if not torch.cuda.is_available():
    raise RuntimeError("Torch runtime has no CUDA device")
device = torch.cuda.current_device()
capability = tuple(torch.cuda.get_device_capability(device))
expected_arch = f"sm_{capability[0]}{capability[1]}"
arch_list = list(torch.cuda.get_arch_list())
if expected_arch not in arch_list:
    raise RuntimeError(f"Torch runtime lacks {expected_arch}: {arch_list}")
tiny = torch.arange(8, device="cuda", dtype=torch.float32).square().sum()
boxes = torch.tensor([[0., 0., 2., 2.], [0., 0., 1., 1.]], device="cuda")
scores = torch.tensor([0.9, 0.8], device="cuda")
kept = nms(boxes, scores, 0.5)
torch.cuda.synchronize()
if float(tiny.item()) != 140.0 or kept.cpu().tolist() != [0, 1]:
    raise RuntimeError("Torch CUDA smoke result is invalid")
print(json.dumps({
    "kind": "torch",
    "executable": sys.executable,
    "torch_version": torch.__version__,
    "torchvision_version": torchvision.__version__,
    "cuda_version": torch.version.cuda,
    "device_name": torch.cuda.get_device_name(device),
    "device_capability": list(capability),
    "arch_list": arch_list,
    "required_arch": expected_arch,
    "tiny_cuda_sum": float(tiny.item()),
    "torchvision_nms_indices": kept.cpu().tolist(),
}, sort_keys=True))
"""

JAX_PREFLIGHT = r"""
import importlib.metadata
import json
import sys

import flax
import jax
import jax.numpy as jnp
import openpi
import orbax.checkpoint

if jax.default_backend() != "gpu":
    raise RuntimeError(f"JAX runtime backend is {jax.default_backend()!r}, expected 'gpu'")
tiny = jax.jit(lambda value: jnp.square(value).sum())(jnp.arange(8, dtype=jnp.float32))
tiny.block_until_ready()
if float(tiny) != 140.0:
    raise RuntimeError("JAX GPU smoke result is invalid")
print(json.dumps({
    "kind": "jax",
    "executable": sys.executable,
    "jax_version": jax.__version__,
    "flax_version": flax.__version__,
    "orbax_checkpoint_version": importlib.metadata.version("orbax-checkpoint"),
    "openpi_version": importlib.metadata.version("openpi"),
    "backend": jax.default_backend(),
    "devices": [str(device) for device in jax.devices()],
    "tiny_jit_sum": float(tiny),
}, sort_keys=True))
"""


@dataclass(frozen=True)
class FormalRelease:
    evidence_path: Path
    evidence_sha256: str
    checkpoint_root: Path
    checkpoint_dir: Path
    checkpoint_step: int
    checkpoint_metadata_sha256: str
    run: dict[str, Any]
    complete: dict[str, Any]
    release_scope: str = "formal"


def stage_python(stage: str, *, torch_python: Path, jax_python: Path) -> Path:
    try:
        runtime = RUNTIME_STAGE_MAP[stage]
    except KeyError as error:
        raise ValueError(f"Unknown deployment stage: {stage}") from error
    return torch_python if runtime == "torch" else jax_python


def resolved_runtime_stage_map(torch_python: Path, jax_python: Path) -> dict[str, dict[str, str]]:
    return {
        stage: {
            "runtime": runtime,
            "executable": str(stage_python(stage, torch_python=torch_python, jax_python=jax_python)),
        }
        for stage, runtime in RUNTIME_STAGE_MAP.items()
    }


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


def load_torch_checkpoint(path: Path) -> dict[str, Any]:
    payload = importlib.import_module("torch").load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected checkpoint mapping: {path}")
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


def _git_output(worktree: Path, *arguments: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(worktree), *arguments])


def code_fingerprint(worktree: Path) -> dict[str, Any]:
    """Fingerprint HEAD plus staged, unstaged, and untracked worktree state."""
    commit = _git_output(worktree, "rev-parse", "HEAD").decode().strip()
    status = _git_output(worktree, "status", "--porcelain=v1", "-z", "--untracked-files=all")
    tracked_diff = _git_output(worktree, "diff", "HEAD", "--binary", "--no-ext-diff")
    untracked = [
        Path(path.decode("utf-8"))
        for path in _git_output(worktree, "ls-files", "--others", "--exclude-standard", "-z").split(b"\0")
        if path
    ]
    untracked_sha256 = {path.as_posix(): sha256_file(worktree / path) for path in sorted(untracked)}
    return {
        "commit": commit,
        "status_porcelain_v1_sha256": hashlib.sha256(status).hexdigest(),
        "tracked_diff_sha256": hashlib.sha256(tracked_diff).hexdigest(),
        "untracked_files_sha256": untracked_sha256,
    }


def require_refit_worktree(worktree: Path) -> dict[str, Any]:
    """Reject mutable code except for the frozen user-owned lockfile delta."""
    staged = subprocess.run(
        ["git", "-C", str(worktree), "diff", "--cached", "--quiet"], check=False
    )
    if staged.returncode not in (0, 1):
        raise RuntimeError("Could not inspect staged refit worktree changes")
    if staged.returncode == 1:
        raise RuntimeError("Deployment refit forbids staged worktree changes")
    untracked = _git_output(worktree, "ls-files", "--others", "--exclude-standard", "-z")
    if untracked:
        raise RuntimeError("Deployment refit forbids untracked worktree changes")
    status = _git_output(worktree, "status", "--porcelain=v1", "-z", "--untracked-files=all")
    expected = f" M {DEPLOYMENT_ALLOWED_DIRTY_FILE}".encode() + b"\0"
    if status != expected:
        raise RuntimeError("Deployment refit requires only the frozen user-owned uv.lock delta")
    dirty_path = worktree / DEPLOYMENT_ALLOWED_DIRTY_FILE
    if sha256_file(dirty_path) != DEPLOYMENT_ALLOWED_DIRTY_SHA256:
        raise RuntimeError("Deployment refit uv.lock does not match the frozen user-owned content")
    return {
        **code_fingerprint(worktree),
        "allowed_dirty_files_sha256": {
            DEPLOYMENT_ALLOWED_DIRTY_FILE: DEPLOYMENT_ALLOWED_DIRTY_SHA256,
        },
    }


def require_absolute_file(path: Path, label: str) -> Path:
    expanded = path.expanduser()
    if not expanded.is_absolute():
        raise ValueError(f"{label} must be an absolute path: {path}")
    absolute = Path(os.path.abspath(expanded))
    if not absolute.is_file():
        raise FileNotFoundError(f"{label} does not exist: {absolute}")
    return absolute


def _run_runtime_probe(
    python: Path,
    probe: str,
    *,
    kind: str,
    pythonpath: str,
    runner: Any = subprocess.run,
) -> dict[str, Any]:
    env = os.environ.copy()
    env["PYTHONPATH"] = pythonpath
    result = runner(
        [str(python), "-c", probe],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()
        raise RuntimeError(f"{kind} runtime preflight failed ({result.returncode}): {detail}")
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError(f"{kind} runtime preflight returned no JSON")
    try:
        report = json.loads(lines[-1])
    except json.JSONDecodeError as error:
        raise RuntimeError(f"{kind} runtime preflight returned invalid JSON") from error
    if not isinstance(report, dict) or report.get("kind") != kind:
        raise RuntimeError(f"{kind} runtime preflight identity is invalid")
    reported_executable = Path(str(report.get("executable", "")))
    if not reported_executable.is_absolute() or not reported_executable.samefile(python):
        raise RuntimeError(f"{kind} runtime resolved a different interpreter: {reported_executable}")
    report["executable_sha256"] = sha256_file(python)
    return report


def runtime_preflight(
    torch_python: Path,
    jax_python: Path,
    *,
    pythonpath: str,
    runner: Any = subprocess.run,
) -> dict[str, dict[str, Any]]:
    torch_python = require_absolute_file(torch_python, "Torch Python")
    jax_python = require_absolute_file(jax_python, "JAX Python")
    return {
        "torch": _run_runtime_probe(
            torch_python, TORCH_PREFLIGHT, kind="torch", pythonpath=pythonpath, runner=runner
        ),
        "jax": _run_runtime_probe(jax_python, JAX_PREFLIGHT, kind="jax", pythonpath=pythonpath, runner=runner),
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                raise ValueError(f"Formal evidence contains a blank line at {line_number}")
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"Formal evidence record {line_number} is not an object")
            records.append(record)
    if not records:
        raise ValueError("Formal evidence is empty")
    return records


def validate_formal_parameter_records(records: list[dict[str, Any]], complete: dict[str, Any]) -> None:
    expected_params_steps = [0, 100, FORMAL_STEPS]
    if complete.get("params_state_steps") != expected_params_steps:
        raise ValueError("Formal evidence parameter milestones are not [0, 100, 35000]")
    params_records = [record for record in records if record.get("record") == "params"]
    if [record.get("state_step") for record in params_records] != expected_params_steps:
        raise ValueError("Formal evidence parameter records do not match completion milestones")
    expected_milestones = [["state0"], ["state100"], ["final"]]
    if [record.get("milestones") for record in params_records] != expected_milestones:
        raise ValueError("Formal evidence parameter record milestones are invalid")
    final_params = params_records[-1]
    for field in ("trainable_params", "frozen_params", "full_params"):
        complete_value = complete.get(f"final_{field}")
        if not isinstance(complete_value, dict) or not complete_value:
            raise ValueError(f"Formal evidence complete record lacks {field}")
        if final_params.get(field) != complete_value:
            raise ValueError(f"Formal evidence complete {field} differs from final parameter record")


def require_formal_release(evidence_path: Path, checkpoint_root: Path) -> FormalRelease:
    evidence_path = require_absolute_file(evidence_path, "Formal evidence")
    checkpoint_root = checkpoint_root.expanduser()
    if not checkpoint_root.is_absolute():
        raise ValueError(f"Formal checkpoint root must be an absolute path: {checkpoint_root}")
    checkpoint_root = checkpoint_root.resolve()
    if not checkpoint_root.is_dir():
        raise FileNotFoundError(f"Formal checkpoint root does not exist: {checkpoint_root}")

    records = _load_jsonl(evidence_path)
    for index, record in enumerate(records):
        if record.get("schema") != FORMAL_EVIDENCE_SCHEMA or record.get("version") != 2:
            raise ValueError(f"Formal evidence record {index} is not schema v2")
    runs = [record for record in records if record.get("record") == "run"]
    complete_records = [record for record in records if record.get("record") == "complete"]
    if len(runs) != 1 or records[0] is not runs[0]:
        raise ValueError("Formal evidence must begin with exactly one run record")
    if len(complete_records) != 1 or records[-1] is not complete_records[0]:
        raise ValueError("Formal evidence must end with exactly one complete record")
    run_record = runs[0]
    complete = complete_records[0]
    if (
        run_record.get("config") != FORMAL_CONFIG
        or run_record.get("exp_name") != FORMAL_EXP_NAME
        or run_record.get("num_train_steps") != FORMAL_STEPS
        or run_record.get("start_step") != 0
    ):
        raise ValueError("Formal evidence run identity is not the frozen 35k contract")
    training_commit = run_record.get("git_commit")
    if (
        not isinstance(training_commit, str)
        or len(training_commit) != 40
        or any(character not in "0123456789abcdef" for character in training_commit)
    ):
        raise ValueError("Formal evidence training git commit is invalid")
    if complete.get("state_step") != FORMAL_STEPS or complete.get("metric_count") != FORMAL_STEPS:
        raise ValueError("Formal evidence completion counts are not 35,000")
    metric_records = [record for record in records if record.get("record") == "metrics"]
    if len(metric_records) != FORMAL_STEPS:
        raise ValueError("Formal evidence metric records do not cover all 35,000 state steps")
    for state_step, metric in enumerate(metric_records, start=1):
        if metric.get("state_step") != state_step or metric.get("step") != state_step - 1:
            raise ValueError("Formal evidence metric state steps are not contiguous")
    validate_formal_parameter_records(records, complete)

    final_state_step = int(complete["state_step"])
    expected_checkpoint_step = final_state_step - 1
    candidates = []
    for child in checkpoint_root.iterdir():
        if not child.is_dir() or not child.name.isdecimal():
            continue
        step = int(child.name)
        if step != expected_checkpoint_step:
            continue
        metadata_path = child / ORBAX_STEP_METADATA
        if not metadata_path.is_file():
            continue
        metadata = read_json(metadata_path)
        commit_timestamp = metadata.get("commit_timestamp_nsecs")
        if isinstance(commit_timestamp, bool) or not isinstance(commit_timestamp, int) or commit_timestamp <= 0:
            continue
        for item in ("train_state", "params"):
            item_metadata = child / item / ORBAX_ITEM_METADATA
            if not item_metadata.is_file():
                raise ValueError(f"Final Orbax checkpoint lacks committed {item} metadata: {item_metadata}")
        candidates.append((step, child, metadata_path))
    if not candidates:
        raise ValueError("No committed final Orbax checkpoint matches the formal evidence")
    checkpoint_step, checkpoint_dir, metadata_path = max(candidates)
    numeric_steps = [int(path.name) for path in checkpoint_root.iterdir() if path.is_dir() and path.name.isdecimal()]
    if numeric_steps and max(numeric_steps) > checkpoint_step:
        raise ValueError("Formal checkpoint root contains a later numeric checkpoint than the completed release")
    return FormalRelease(
        evidence_path=evidence_path,
        evidence_sha256=sha256_file(evidence_path),
        checkpoint_root=checkpoint_root,
        checkpoint_dir=checkpoint_dir,
        checkpoint_step=checkpoint_step,
        checkpoint_metadata_sha256=sha256_file(metadata_path),
        run=run_record,
        complete=complete,
    )


def require_milestone_release(
    evidence_path: Path,
    checkpoint_root: Path,
    checkpoint_step: int,
    snapshot_path: Path,
) -> FormalRelease:
    evidence_path = require_absolute_file(evidence_path, "Milestone source evidence")
    checkpoint_root = checkpoint_root.expanduser()
    if not checkpoint_root.is_absolute():
        raise ValueError(f"Milestone checkpoint root must be an absolute path: {checkpoint_root}")
    checkpoint_root = checkpoint_root.resolve()
    if not checkpoint_root.is_dir():
        raise FileNotFoundError(f"Milestone checkpoint root does not exist: {checkpoint_root}")
    if checkpoint_step < 0 or checkpoint_step + 1 >= FORMAL_STEPS:
        raise ValueError(f"Milestone checkpoint step must be in [0, {FORMAL_STEPS - 1})")
    state_step = checkpoint_step + 1

    records = _load_jsonl(evidence_path)
    for index, record in enumerate(records):
        if record.get("schema") != FORMAL_EVIDENCE_SCHEMA or record.get("version") != 2:
            raise ValueError(f"Milestone evidence record {index} is not schema v2")
    runs = [record for record in records if record.get("record") == "run"]
    if len(runs) != 1 or records[0] is not runs[0]:
        raise ValueError("Milestone evidence must begin with exactly one run record")
    run_record = runs[0]
    if (
        run_record.get("config") != FORMAL_CONFIG
        or run_record.get("exp_name") != FORMAL_EXP_NAME
        or run_record.get("num_train_steps") != FORMAL_STEPS
        or run_record.get("start_step") != 0
    ):
        raise ValueError("Milestone evidence run identity is not the frozen 35k contract")
    training_commit = run_record.get("git_commit")
    if (
        not isinstance(training_commit, str)
        or len(training_commit) != 40
        or any(character not in "0123456789abcdef" for character in training_commit)
    ):
        raise ValueError("Milestone evidence training git commit is invalid")

    metric_records = [
        record
        for record in records
        if record.get("record") == "metrics" and int(record.get("state_step", -1)) <= state_step
    ]
    if len(metric_records) != state_step:
        raise ValueError(f"Milestone evidence does not contain exactly {state_step} metric records")
    for expected_state_step, metric in enumerate(metric_records, start=1):
        if metric.get("state_step") != expected_state_step or metric.get("step") != expected_state_step - 1:
            raise ValueError("Milestone evidence metric state steps are not contiguous")
    expected_params_steps = [0] + ([100] if state_step >= 100 else [])
    params_records = [
        record
        for record in records
        if record.get("record") == "params" and int(record.get("state_step", -1)) <= state_step
    ]
    if [record.get("state_step") for record in params_records] != expected_params_steps:
        raise ValueError(f"Milestone parameter records must be {expected_params_steps}")
    expected_milestones = [["state0"]] + ([["state100"]] if state_step >= 100 else [])
    if [record.get("milestones") for record in params_records] != expected_milestones:
        raise ValueError("Milestone parameter record labels are invalid")

    checkpoint_dir = checkpoint_root / str(checkpoint_step)
    metadata_path = checkpoint_dir / ORBAX_STEP_METADATA
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Milestone Orbax checkpoint is not committed: {metadata_path}")
    metadata = read_json(metadata_path)
    commit_timestamp = metadata.get("commit_timestamp_nsecs")
    if isinstance(commit_timestamp, bool) or not isinstance(commit_timestamp, int) or commit_timestamp <= 0:
        raise ValueError("Milestone Orbax checkpoint commit timestamp is invalid")
    for item in ("train_state", "params"):
        item_metadata = checkpoint_dir / item / ORBAX_ITEM_METADATA
        if not item_metadata.is_file():
            raise ValueError(f"Milestone Orbax checkpoint lacks committed {item} metadata: {item_metadata}")

    snapshot_records = [
        record
        for record in records
        if record is run_record
        or (
            record.get("record") in {"metrics", "params"}
            and int(record.get("state_step", -1)) <= state_step
        )
    ]
    snapshot_path = snapshot_path.expanduser().resolve()
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot_bytes = b"".join(
        (json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        for record in snapshot_records
    )
    if snapshot_path.exists():
        if snapshot_path.read_bytes() != snapshot_bytes:
            raise ValueError(f"Existing milestone evidence snapshot differs from source: {snapshot_path}")
    else:
        with snapshot_path.open("xb") as stream:
            stream.write(snapshot_bytes)
    return FormalRelease(
        evidence_path=snapshot_path,
        evidence_sha256=sha256_file(snapshot_path),
        checkpoint_root=checkpoint_root,
        checkpoint_dir=checkpoint_dir,
        checkpoint_step=checkpoint_step,
        checkpoint_metadata_sha256=sha256_file(metadata_path),
        run=run_record,
        complete={"state_step": state_step, "metric_count": state_step},
        release_scope="milestone_exploratory",
    )


def formal_training_manifest(release: FormalRelease) -> dict[str, Any]:
    return {
        "evidence_path": str(release.evidence_path),
        "evidence_sha256": release.evidence_sha256,
        "evidence_schema": FORMAL_EVIDENCE_SCHEMA,
        "config": release.run["config"],
        "exp_name": release.run["exp_name"],
        "training_git_commit": release.run.get("git_commit"),
        "state_step": release.complete["state_step"],
        "metric_count": release.complete["metric_count"],
        "checkpoint_root": str(release.checkpoint_root),
        "checkpoint_dir": str(release.checkpoint_dir),
        "checkpoint_step": release.checkpoint_step,
        "checkpoint_metadata_sha256": release.checkpoint_metadata_sha256,
    }


def provenance_manifest_fields(
    release: FormalRelease,
    runtime_report: dict[str, dict[str, Any]],
    torch_python: Path,
    jax_python: Path,
) -> dict[str, Any]:
    return {
        "formal_training_evidence_sha256": release.evidence_sha256,
        "formal_training": formal_training_manifest(release),
        "runtime_stage_map": resolved_runtime_stage_map(torch_python, jax_python),
        "runtime_preflight": runtime_report,
        "runtime_preflight_sha256": hashlib.sha256(canonical_json(runtime_report)).hexdigest(),
        "runtime_postflight_verified": True,
    }


def milestone_provenance_manifest_fields(
    release: FormalRelease,
    runtime_report: dict[str, dict[str, Any]],
    torch_python: Path,
    jax_python: Path,
) -> dict[str, Any]:
    return {
        "milestone_training_evidence_sha256": release.evidence_sha256,
        "milestone_training": formal_training_manifest(release),
        "runtime_stage_map": resolved_runtime_stage_map(torch_python, jax_python),
        "runtime_preflight": runtime_report,
        "runtime_preflight_sha256": hashlib.sha256(canonical_json(runtime_report)).hexdigest(),
        "runtime_postflight_verified": True,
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
        query = load_torch_checkpoint(query_checkpoint)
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


def run(
    command: list[str],
    *,
    stage: str,
    start_stage: str,
    cwd: Path,
    log: Path,
    pythonpath: str,
) -> None:
    if start_stage == "finalize" or (start_stage == "query" and stage != "query"):
        print(f"[refit] reuse completed stage: {stage}", flush=True)
        return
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
        "formal_evidence",
        "formal_checkpoint_root",
        "torch_python",
        "jax_python",
    ):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--milestone-checkpoint-step", type=int)
    parser.add_argument("--start-stage", choices=("all", "query", "finalize"), default="all")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = args.output_root.expanduser().resolve()
    oof_root = args.oof_root.expanduser().resolve()
    manifest = args.manifest.expanduser().resolve()
    canonical_root = args.canonical_root.expanduser().resolve()
    worktree = Path(__file__).resolve().parents[1]
    scripts = worktree / "scripts"
    if output_root.exists() and args.start_stage == "all":
        raise FileExistsError(f"Deployment output already exists: {output_root}")
    if not output_root.exists() and args.start_stage != "all":
        raise FileNotFoundError(f"Refit resume requires an existing deployment output: {output_root}")
    try:
        output_root.relative_to(worktree)
    except ValueError:
        pass
    else:
        raise ValueError("Deployment output must be outside the refit worktree")
    pythonpath = f"{worktree / 'src'}:{scripts}"
    torch_python = require_absolute_file(args.torch_python, "Torch Python")
    jax_python = require_absolute_file(args.jax_python, "JAX Python")
    code_preflight = require_refit_worktree(worktree)
    runtime_preflight_report = runtime_preflight(torch_python, jax_python, pythonpath=pythonpath)
    milestone_checkpoint_step = getattr(args, "milestone_checkpoint_step", None)
    if milestone_checkpoint_step is None:
        formal_release = require_formal_release(args.formal_evidence, args.formal_checkpoint_root)
    else:
        formal_release = require_milestone_release(
            args.formal_evidence,
            args.formal_checkpoint_root,
            milestone_checkpoint_step,
            output_root / f"evidence_milestone_{milestone_checkpoint_step}.jsonl",
        )
    manifest_json = read_json(manifest)
    if len(manifest_json.get("items", [])) != EXPECTED_EPISODES:
        raise ValueError("Approved manifest does not contain 1,443 items")
    oof_plan_sha256, approved_episodes = require_oof_release(oof_root, manifest_json)
    output_root.mkdir(
        parents=True,
        exist_ok=milestone_checkpoint_step is not None or args.start_stage != "all",
    )
    logs = output_root / "logs"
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
            str(stage_python("detector", torch_python=torch_python, jax_python=jax_python)),
            str(scripts / "train_object_progress_proposal_detector.py"),
            "--manifest", str(manifest), "--proprio-dataset", str(proprio),
            "--router-dataset", str(router), "--output-dir", str(detector),
            "--epochs", str(DETECTOR_EPOCH), "--selected-epoch", str(DETECTOR_EPOCH),
            "--batch-size", "16", "--workers", str(args.workers), "--learning-rate", "1e-4",
            "--deployment-refit",
        ],
        stage="detector", start_stage=args.start_stage,
        cwd=worktree, log=logs / "detector.log", pythonpath=pythonpath,
    )
    run(
        [
            str(stage_python("proposals", torch_python=torch_python, jax_python=jax_python)),
            str(scripts / "export_object_progress_proposals.py"),
            "--manifest", str(manifest), "--proprio-dataset", str(proprio),
            "--router-dataset", str(router), "--checkpoint", str(detector / "selected.pt"),
            "--output-dataset", str(proposals), "--output-report", str(proposal_report),
        ],
        stage="proposals", start_stage=args.start_stage,
        cwd=worktree, log=logs / "proposals.log", pythonpath=pythonpath,
    )
    run(
        [
            str(stage_python("visual_slots", torch_python=torch_python, jax_python=jax_python)),
            str(scripts / "extract_object_progress_visual_slots.py"),
            "--manifest", str(manifest), "--proprio-dataset", str(proprio),
            "--proposal-dataset", str(proposals), "--checkpoint", str(formal_release.checkpoint_dir),
            "--output-dir", str(learned), "--batch-size", "64",
        ],
        stage="visual_slots", start_stage=args.start_stage,
        cwd=worktree, log=logs / "learned_slots.log", pythonpath=pythonpath,
    )
    run(
        [
            str(stage_python("tracking_features", torch_python=torch_python, jax_python=jax_python)),
            str(scripts / "project_object_progress_tracking_features.py"),
            "--visual-slots", str(learned / "learned_visual_slots.float16.npy"),
            "--visual-report", str(learned / "report.json"), "--proposal-dataset", str(proposals),
            "--output-dir", str(tracking),
        ],
        stage="tracking_features", start_stage=args.start_stage,
        cwd=worktree, log=logs / "tracking_features.log", pythonpath=pythonpath,
    )
    run(
        [
            str(stage_python("causal_tracking", torch_python=torch_python, jax_python=jax_python)),
            str(scripts / "run_object_progress_causal_tracking.py"),
            "--proprio-dataset", str(proprio), "--router-dataset", str(router),
            "--proposal-dataset", str(proposals),
            "--tracking-features", str(tracking / "tracking_features.float16.npy"),
            "--tracking-feature-report", str(tracking / "report.json"), "--output-dir", str(causal),
        ],
        stage="causal_tracking", start_stage=args.start_stage,
        cwd=worktree, log=logs / "causal_tracking.log", pythonpath=pythonpath,
    )
    run(
        [
            str(stage_python("tracked_slots", torch_python=torch_python, jax_python=jax_python)),
            str(scripts / "build_object_progress_tracked_slot_dataset.py"),
            "--proprio-dataset", str(proprio), "--router-dataset", str(router),
            "--proposal-dataset", str(proposals), "--track-ids", str(causal / "track_ids.int32.npy"),
            "--gt-assignments", str(causal / "gt_eval_assignments.int8.npy"),
            "--output-dataset", str(tracked / "tracked_slot_dataset.npz"),
            "--output-report", str(tracked / "report.json"),
        ],
        stage="tracked_slots", start_stage=args.start_stage,
        cwd=worktree, log=logs / "tracked_slots.log", pythonpath=pythonpath,
    )
    run(
        [
            str(stage_python("query_index", torch_python=torch_python, jax_python=jax_python)),
            str(scripts / "build_progress_query_index.py"),
            "--sidecar-dir", str(args.sidecar_dir), "--manifest", str(manifest),
            "--libero-root", str(args.libero_root), "--proprio", str(proprio),
            "--tracked-slots", str(tracked / "tracked_slot_dataset.npz"),
            "--proposal-track-ids", str(causal / "track_ids.int32.npy"),
            "--gt-assignments", str(causal / "gt_eval_assignments.int8.npy"),
            "--output-dir", str(index),
        ],
        stage="query_index", start_stage=args.start_stage,
        cwd=worktree, log=logs / "query_index.log", pythonpath=pythonpath,
    )
    run(
        [
            str(stage_python("query_train", torch_python=torch_python, jax_python=jax_python)),
            str(scripts / "train_object_progress.py"),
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
        stage="query", start_stage=args.start_stage,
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
    query_payload = load_torch_checkpoint(query_checkpoint)
    expected_manifest_sha256 = str(manifest_json["manifest_sha256"])
    if (
        query_payload.get("epoch") != QUERY_EPOCH
        or not query_payload.get("deployment_refit")
        or query_payload.get("config", {}).get("deployment_refit") is not True
        or query_payload.get("config", {}).get("train_episodes") != EXPECTED_EPISODES
    ):
        raise ValueError("Deployment Query checkpoint does not bind the fixed refit contract")
    detector_payload = load_torch_checkpoint(detector / "selected.pt")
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
    code_postflight = require_refit_worktree(worktree)
    if code_postflight != code_preflight:
        raise RuntimeError("Refit worktree provenance changed during deployment")
    runtime_postflight_report = runtime_preflight(torch_python, jax_python, pythonpath=pythonpath)
    if runtime_postflight_report != runtime_preflight_report:
        raise RuntimeError("Refit runtime provenance changed during deployment")
    code = {**code_preflight, "postflight_verified": True}
    milestone_release = formal_release.release_scope == "milestone_exploratory"
    release_provenance = (
        milestone_provenance_manifest_fields(
            formal_release,
            runtime_preflight_report,
            torch_python,
            jax_python,
        )
        if milestone_release
        else provenance_manifest_fields(
            formal_release,
            runtime_preflight_report,
            torch_python,
            jax_python,
        )
    )
    release_assets = (
        {
            "milestone_training_evidence": str(formal_release.evidence_path),
            "milestone_action_checkpoint": str(formal_release.checkpoint_dir),
        }
        if milestone_release
        else {
            "formal_training_evidence": str(formal_release.evidence_path),
            "formal_action_checkpoint": str(formal_release.checkpoint_dir),
        }
    )
    release_hashes = (
        {
            "milestone_training_evidence": formal_release.evidence_sha256,
            "milestone_action_checkpoint_metadata": formal_release.checkpoint_metadata_sha256,
            "milestone_action_checkpoint_tree_sha256": sha256_tree(formal_release.checkpoint_dir),
        }
        if milestone_release
        else {
            "formal_training_evidence": formal_release.evidence_sha256,
            "formal_action_checkpoint_metadata": formal_release.checkpoint_metadata_sha256,
            "formal_action_checkpoint_tree_sha256": sha256_tree(formal_release.checkpoint_dir),
        }
    )
    deployment_manifest = {
        "schema": (
            "object_progress_milestone_refit_v1"
            if milestone_release
            else "object_progress_deployment_refit_v1"
        ),
        "status": "EXPLORATORY_PASS" if milestone_release else "PASS",
        "release_scope": formal_release.release_scope,
        "manifest_sha256": manifest_json.get("manifest_sha256") or hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "manifest_file_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "oof_plan_sha256": oof_plan_sha256,
        "approved_episode_count": len(approved_episodes),
        "approved_episode_set_sha256": episode_set_sha256(approved_episodes),
        "deployment_query_episode_set_sha256": episode_set_sha256(query_episode_names),
        "preselected_epochs": {"detector": DETECTOR_EPOCH, "query": QUERY_EPOCH},
        "code": code,
        **release_provenance,
        "refit_config": {
            "detector_epochs": DETECTOR_EPOCH,
            "query_epochs": 20,
            "detector_selected_epoch": DETECTOR_EPOCH,
            "query_selected_epoch": QUERY_EPOCH,
            "query_seed": 17,
            "query_stride": 1,
            "workers": args.workers,
        },
        "serve_base_config": SERVE_BASE_CONFIG,
        "assets": {
            "detector_checkpoint": str(detector / "selected.pt"),
            "proposal_dataset": str(proposals),
            "query_checkpoint": str(query_checkpoint),
            "language_features": str(features / "language_features.float16.npy"),
            "proprio_dataset": str(proprio),
            "proposal_code_dir": str(scripts),
            "torch_worker": str(scripts / "object_progress_torch_worker.py"),
            **{label: str(path) for label, path in report_paths.items()},
            "sidecar_dir": str(args.sidecar_dir),
            "annotation_approval_report": str(args.annotation_approval_report),
            "libero_plus_index": str(args.libero_plus_index),
            **release_assets,
            "worker_dir": str(output_root / "worker"),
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
            **release_hashes,
            "torch_worker": sha256_file(scripts / "object_progress_torch_worker.py"),
            **{label: sha256_tree(path) for label, path in asset_paths.items()},
        },
    }
    manifest_name = "milestone_manifest.json" if milestone_release else "deployment_manifest.json"
    write_json(output_root / manifest_name, deployment_manifest)
    print(json.dumps(deployment_manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
