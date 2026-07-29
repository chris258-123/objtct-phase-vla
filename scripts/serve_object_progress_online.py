#!/usr/bin/env python3
"""Serve the unified pi0.5 policy with causal ObjectProgress state."""

from __future__ import annotations

import argparse
import dataclasses
import os
from pathlib import Path
import re

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np
from openpi_client import deployment_provenance

from openpi.policies import object_progress_online
from openpi.policies import policy_config
from openpi.policies import stage3e_matched_noise
from openpi.serving import websocket_policy_server
from openpi.training import config as config_lib

SCENE_PREFIX = re.compile(r"^(?:kitchen|living room|study) scene\d+ ")


def normalize_prompt(value: str) -> str:
    return " ".join(value.lower().replace("_", " ").split())


def task_language_from_dataset_name(value: str) -> str:
    parts = str(value).split("::", 1)
    if len(parts) != 2:
        raise ValueError(f"Task name has no suite prefix: {value!r}")
    return SCENE_PREFIX.sub("", normalize_prompt(parts[1]))


def load_task_map(path: Path) -> dict[str, int]:
    with np.load(path, allow_pickle=False) as archive:
        if "task_names" not in archive:
            raise ValueError("proprio dataset has no task_names array")
        names = [task_language_from_dataset_name(name) for name in archive["task_names"]]
    task_map = {name: index for index, name in enumerate(names)}
    if len(names) != 40 or len(task_map) != 40:
        raise ValueError(f"Frozen task-language map must contain exactly 40 unique tasks, got {len(task_map)}")
    return task_map


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--base-config", default="pi05_libero")
    parser.add_argument(
        "--action-horizon",
        type=int,
        help="Optional experimental inference action horizon; defaults to the base-config horizon.",
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--torch-python", type=Path, required=True)
    parser.add_argument("--torch-worker", type=Path, required=True)
    parser.add_argument("--worker-dir", type=Path, required=True)
    parser.add_argument("--progress-checkpoint", type=Path, required=True)
    parser.add_argument("--progress-checkpoint-sha256", required=True)
    parser.add_argument("--detector-checkpoint", type=Path, required=True)
    parser.add_argument("--detector-checkpoint-sha256", required=True)
    parser.add_argument("--language-features", type=Path, required=True)
    parser.add_argument("--language-features-sha256", required=True)
    parser.add_argument("--normalization-json", type=Path, required=True)
    parser.add_argument("--normalization-sha256", required=True)
    parser.add_argument("--progress-config-json", type=Path, required=True)
    parser.add_argument("--progress-config-sha256", required=True)
    parser.add_argument("--source-fingerprints-json", type=Path, required=True)
    parser.add_argument("--source-fingerprints-sha256", required=True)
    parser.add_argument("--proposal-report", type=Path, required=True)
    parser.add_argument("--proposal-report-sha256", required=True)
    parser.add_argument("--learned-slots-report", type=Path, required=True)
    parser.add_argument("--learned-slots-report-sha256", required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--proposal-code-dir", type=Path, required=True)
    parser.add_argument("--proprio-dataset", type=Path, required=True)
    parser.add_argument("--torch-device", default="cuda")
    parser.add_argument(
        "--action-input-orientation",
        choices=object_progress_online.ACTION_INPUT_ORIENTATIONS,
        default="training_horizontal_flip",
    )
    parser.add_argument("--deployment-manifest", type=Path)
    parser.add_argument("--skip-provenance-checks", action="store_true")
    return parser.parse_args()


def main(args: argparse.Namespace | None = None) -> None:
    if args is None:
        args = parse_args()
    args.deployment_identity = (
        deployment_provenance.deployment_identity(args.deployment_manifest)
        if args.deployment_manifest is not None
        else None
    )
    base_config = config_lib.get_config(args.base_config)
    action_horizon = args.action_horizon or base_config.model.action_horizon
    if action_horizon <= 0:
        raise ValueError(f"--action-horizon must be positive, got {action_horizon}")
    model_config = dataclasses.replace(
        base_config.model,
        action_horizon=action_horizon,
        pi05=True,
        object_progress_conditioning=True,
        por=False,
        phase_only=False,
        phase_moe=False,
        phase_guarded=False,
        phase_token=False,
        torfa=False,
        train_spatial_augmentation=False,
    )
    train_config = dataclasses.replace(base_config, model=model_config)
    policy = policy_config.create_trained_policy(train_config, args.checkpoint_dir)
    worker_command = [
        str(args.torch_python),
        str(args.torch_worker),
        "--progress-checkpoint",
        str(args.progress_checkpoint),
        "--progress-checkpoint-sha256",
        args.progress_checkpoint_sha256,
        "--detector-checkpoint",
        str(args.detector_checkpoint),
        "--detector-checkpoint-sha256",
        args.detector_checkpoint_sha256,
        "--language-features",
        str(args.language_features),
        "--language-features-sha256",
        args.language_features_sha256,
        "--normalization-json",
        str(args.normalization_json),
        "--normalization-sha256",
        args.normalization_sha256,
        "--progress-config-json",
        str(args.progress_config_json),
        "--progress-config-sha256",
        args.progress_config_sha256,
        "--source-fingerprints-json",
        str(args.source_fingerprints_json),
        "--source-fingerprints-sha256",
        args.source_fingerprints_sha256,
        "--proposal-report",
        str(args.proposal_report),
        "--proposal-report-sha256",
        args.proposal_report_sha256,
        "--learned-slots-report",
        str(args.learned_slots_report),
        "--learned-slots-report-sha256",
        args.learned_slots_report_sha256,
        "--manifest-sha256",
        args.manifest_sha256,
        "--proposal-code-dir",
        str(args.proposal_code_dir),
        "--device",
        args.torch_device,
    ]
    if args.skip_provenance_checks:
        worker_command.append("--skip-provenance-checks")
    worker = object_progress_online.PersistentObjectProgressWorker(worker_command, work_dir=args.worker_dir)
    online_policy = stage3e_matched_noise.Stage3eMatchedNoisePolicy(
        object_progress_online.ObjectProgressOnlinePolicy(
            policy,
            # OpenPI's Policy intentionally keeps the loaded model as an internal
            # attribute; online SigLIP reuse requires that exact frozen instance.
            encoder=object_progress_online.SiglipHistoryEncoder(policy._model),  # noqa: SLF001
            worker=worker,
            task_map=load_task_map(args.proprio_dataset),
            action_input_orientation=getattr(
                args,
                "action_input_orientation",
                "training_horizontal_flip",
            ),
        ),
        action_horizon=model_config.action_horizon,
    )
    metadata = online_policy.metadata
    release_identity = getattr(args, "deployment_identity", None)
    if release_identity is not None:
        if release_identity.get("schema") != deployment_provenance.DEPLOYMENT_IDENTITY_SCHEMA:
            raise ValueError("Deployment server identity has an unsupported schema")
        metadata = {**metadata, deployment_provenance.SERVER_METADATA_KEY: release_identity}
    server = websocket_policy_server.WebsocketPolicyServer(
        policy=online_policy,
        host=args.host,
        port=args.port,
        metadata=metadata,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
