#!/usr/bin/env python3
"""Persistent learned-proposal + ObjectProgressQuery online worker."""

from __future__ import annotations

import argparse
from dataclasses import fields
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np
from object_progress_orientation import FLIP_CONTRACT
from object_progress_orientation import OPENPI_VIEW_NAMES
from object_progress_orientation import ORIENTATION
from object_progress_orientation import SOURCE_VIEW_NAMES
from object_progress_orientation import VIEW_MAPPING
import torch

from openpi.training.object_progress_online import FEATURE_DIM
from openpi.training.object_progress_online import GEOMETRY_DIM
from openpi.training.object_progress_online import MAX_SLOTS
from openpi.training.object_progress_online import OnlineObjectProgressEngine
from openpi.training.object_progress_online import OnlineProgressInputs
from openpi.training.object_progress_online import ProgressNormalization
from openpi.training.progress_query import ObjectProgressQuery
from openpi.training.progress_query import ProgressQueryConfig

SHA256 = re.compile(r"[0-9a-f]{64}")
INPUT_FIELDS = {
    "current_base",
    "visual_history",
    "patch_tokens",
    "state",
    "valid",
    "previous_action",
    "previous_action_valid",
    "task_index",
}


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_hash(path: Path, expected: str, *, name: str) -> None:
    if SHA256.fullmatch(expected) is None:
        raise ValueError(f"{name} expected hash must be a lowercase SHA256")
    actual = file_sha256(path)
    if actual != expected:
        raise ValueError(f"{name} hash mismatch: {actual} != {expected}")


def exact_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


class LearnedProposalExtractor:
    def __init__(self, *, checkpoint: Path, code_dir: Path, device: torch.device) -> None:
        sys.path.insert(0, str(code_dir))
        from object_progress_proposal_ops import IMAGE_SIZE
        from object_progress_proposal_ops import xyxy_to_geometry
        from object_progress_visual_slot_ops import pool_proposals
        from train_object_progress_proposal_detector import create_model

        self.image_size = IMAGE_SIZE
        self.xyxy_to_geometry = xyxy_to_geometry
        self.pool_proposals = pool_proposals
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if (
            payload.get("orientation") != ORIENTATION
            or payload.get("flip_contract") != FLIP_CONTRACT
            or payload.get("future_frame_inputs") is not False
            or payload.get("source_views") != list(SOURCE_VIEW_NAMES)
            or payload.get("openpi_views") != list(OPENPI_VIEW_NAMES)
            or payload.get("view_mapping") != VIEW_MAPPING
        ):
            raise ValueError("Proposal checkpoint violates the canonical orientation contract")
        self.model = create_model()
        self.model.load_state_dict(payload["state_dict"], strict=True)
        self.model.to(device).eval()
        self.device = device

    def __call__(
        self,
        image: np.ndarray,
        patch_tokens: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if image.shape != (256, 256, 3) or image.dtype != np.uint8:
            raise ValueError(f"current_base must be (256,256,3)/uint8, got {image.shape}/{image.dtype}")
        if patch_tokens.shape != (256, FEATURE_DIM) or patch_tokens.dtype != np.float32:
            raise ValueError(
                f"patch_tokens must be {(256, FEATURE_DIM)}/float32, got {patch_tokens.shape}/{patch_tokens.dtype}"
            )
        with torch.inference_mode():
            output = self.model([torch.from_numpy(image.copy()).permute(2, 0, 1).float().div_(255).to(self.device)])[0]
        boxes = output["boxes"][:MAX_SLOTS].detach().cpu().numpy().astype(np.float32)
        scores = output["scores"][:MAX_SLOTS].detach().cpu().numpy().astype(np.float32)
        geometry = np.zeros((MAX_SLOTS, GEOMETRY_DIM), dtype=np.float32)
        mask = np.zeros(MAX_SLOTS, dtype=np.bool_)
        count = len(boxes)
        geometry[:count] = self.xyxy_to_geometry(np.clip(boxes / self.image_size, 0, 1), scores)
        mask[:count] = True
        geometry = geometry.astype(np.float16).astype(np.float32)
        features = (
            self.pool_proposals(
                patch_tokens[None],
                geometry[None],
                mask[None],
            )[0]
            .astype(np.float16)
            .astype(np.float32)
        )
        if features.shape != (MAX_SLOTS, FEATURE_DIM):
            raise ValueError(f"Learned proposal pool returned {features.shape}")
        return features, geometry, mask


class Worker:
    def __init__(self, args: argparse.Namespace) -> None:
        if not args.skip_provenance_checks:
            require_hash(args.progress_checkpoint, args.progress_checkpoint_sha256, name="progress checkpoint")
            require_hash(args.detector_checkpoint, args.detector_checkpoint_sha256, name="proposal detector")
            require_hash(args.language_features, args.language_features_sha256, name="language features")
            require_hash(args.normalization_json, args.normalization_sha256, name="normalization")
            require_hash(args.progress_config_json, args.progress_config_sha256, name="progress config")
            require_hash(
                args.source_fingerprints_json,
                args.source_fingerprints_sha256,
                name="source fingerprints",
            )
            require_hash(args.proposal_report, args.proposal_report_sha256, name="proposal report")
            require_hash(args.learned_slots_report, args.learned_slots_report_sha256, name="learned-slots report")

        checkpoint = torch.load(args.progress_checkpoint, map_location="cpu", weights_only=False)
        run_config = exact_json(args.progress_config_json)
        normalization_payload = exact_json(args.normalization_json)
        source_fingerprints = exact_json(args.source_fingerprints_json)
        proposal_report = exact_json(args.proposal_report)
        learned_slots_report = exact_json(args.learned_slots_report)
        if checkpoint.get("config") != run_config:
            raise ValueError("Progress checkpoint config differs from authenticated progress_config JSON")
        if checkpoint.get("normalization") != normalization_payload:
            raise ValueError("Progress checkpoint normalization differs from authenticated normalization JSON")
        if checkpoint.get("source_fingerprints") != source_fingerprints:
            raise ValueError("Progress checkpoint sources differ from authenticated source_fingerprints JSON")
        if not args.skip_provenance_checks and source_fingerprints.get("language_features") != args.language_features_sha256:
            raise ValueError("Progress checkpoint is bound to different language features")
        if not args.skip_provenance_checks and source_fingerprints.get("learned_slots_report") != args.learned_slots_report_sha256:
            raise ValueError("Progress checkpoint is bound to a different learned-slots report")
        if learned_slots_report.get("status") != "PASS" or proposal_report.get("status") != "PASS":
            raise ValueError("Learned proposal artifacts are not released PASS artifacts")
        for name, report in (("proposal", proposal_report), ("learned-slots", learned_slots_report)):
            if (
                report.get("orientation") != ORIENTATION
                or report.get("flip_contract") != FLIP_CONTRACT
                or report.get("future_frame_inputs") is not False
                or report.get("source_views") != list(SOURCE_VIEW_NAMES)
                or report.get("openpi_views") != list(OPENPI_VIEW_NAMES)
                or report.get("view_mapping") != VIEW_MAPPING
            ):
                raise ValueError(f"{name} report violates the canonical orientation contract")
        if not args.skip_provenance_checks and (
            learned_slots_report.get("manifest_sha256") != args.manifest_sha256
            or proposal_report.get("manifest_sha256") != args.manifest_sha256
        ):
            raise ValueError("Learned proposal artifacts are bound to a different manifest")
        if not args.skip_provenance_checks and proposal_report.get("detector_checkpoint_sha256") != args.detector_checkpoint_sha256:
            raise ValueError("Proposal report is bound to a different detector checkpoint")
        if not args.skip_provenance_checks and learned_slots_report.get("proposal_dataset_sha256") != proposal_report.get("output_sha256"):
            raise ValueError("Learned-slot and proposal reports do not form one authenticated chain")
        if not args.skip_provenance_checks and learned_slots_report.get("visual_slots_sha256") != source_fingerprints.get("learned_slots"):
            raise ValueError("Progress checkpoint is bound to different learned visual slots")
        if (
            learned_slots_report.get("feature_shape", [])[1:] != [MAX_SLOTS, FEATURE_DIM]
            or learned_slots_report.get("feature_dtype") != "float16"
            or learned_slots_report.get("view") != SOURCE_VIEW_NAMES[0]
            or learned_slots_report.get("openpi_view") != OPENPI_VIEW_NAMES[0]
        ):
            raise ValueError("Learned-slot report violates the online proposal feature contract")
        if proposal_report.get("max_proposals") != MAX_SLOTS:
            raise ValueError("Proposal report violates the max-slot contract")
        model_payload = run_config.get("model")
        expected_model_fields = {field.name for field in fields(ProgressQueryConfig)}
        if not isinstance(model_payload, dict) or set(model_payload) != expected_model_fields:
            raise ValueError("Progress checkpoint model config differs from ProgressQueryConfig")
        model_config = ProgressQueryConfig(**model_payload)
        device = torch.device(args.device)
        if device.type == "cuda":
            torch.cuda.set_device(device)
        model = ObjectProgressQuery(model_config)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        normalization = ProgressNormalization.from_payload(normalization_payload)
        self.engine = OnlineObjectProgressEngine(model, normalization, device=device)
        self.proposals = LearnedProposalExtractor(
            checkpoint=args.detector_checkpoint,
            code_dir=args.proposal_code_dir,
            device=device,
        )
        self.language = np.load(args.language_features, allow_pickle=False)
        if self.language.shape != (40, FEATURE_DIM) or self.language.dtype != np.float16:
            raise ValueError(
                f"language_features must be {(40, FEATURE_DIM)}/float16, got "
                f"{self.language.shape}/{self.language.dtype}"
            )

    def reset(self) -> None:
        self.engine.reset()

    def step(self, request: dict[str, Any]) -> None:
        input_path = Path(request["input"]).resolve()
        output_path = Path(request["output"]).resolve()
        with np.load(input_path, allow_pickle=False) as archive:
            if set(archive.files) != INPUT_FIELDS:
                raise ValueError(f"Worker input schema differs: {set(archive.files)}")
            values = {name: np.asarray(archive[name]) for name in INPUT_FIELDS}
        task_index_array = values["task_index"]
        if task_index_array.shape != () or task_index_array.dtype != np.int64:
            raise ValueError("task_index must be an int64 scalar")
        task_index = int(task_index_array)
        if not 0 <= task_index < len(self.language):
            raise ValueError(f"task_index out of range: {task_index}")
        features, geometry, mask = self.proposals(values["current_base"], values["patch_tokens"])
        previous_action_valid_array = values["previous_action_valid"]
        if previous_action_valid_array.shape != () or previous_action_valid_array.dtype != np.bool_:
            raise ValueError("previous_action_valid must be a bool scalar")
        result = self.engine.step(
            episode_id=request.get("episode_id"),
            reset=request.get("reset"),
            request_index=request.get("request_index"),
            inputs=OnlineProgressInputs(
                visual_history=values["visual_history"],
                history_valid=values["valid"],
                proposal_features=features,
                proposal_geometry=geometry,
                proposal_mask=mask,
                proprio_history=values["state"],
                previous_action=values["previous_action"],
                previous_action_valid=bool(previous_action_valid_array),
                language=np.asarray(self.language[task_index], dtype=np.float32),
            ),
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            output_path,
            progress_phase_probabilities=result.progress_phase_probabilities.astype(np.float32),
            progress_role_probabilities=result.progress_role_probabilities.astype(np.float32),
            progress_visual_slots=result.progress_visual_slots.astype(np.float32),
            progress_geometry=result.progress_geometry.astype(np.float32),
            progress_slot_mask=result.progress_slot_mask,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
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
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip-provenance-checks", action="store_true")
    return parser.parse_args()


def main() -> None:
    worker = Worker(parse_args())
    print(json.dumps({"status": "READY"}), flush=True)
    for line in sys.stdin:
        try:
            request = json.loads(line)
            command = request.get("command")
            if command == "reset":
                worker.reset()
            elif command == "step":
                worker.step(request)
            else:
                raise ValueError(f"Unknown worker command: {command!r}")
            response = {"status": "PASS", "command": command}
        except Exception as error:
            worker.reset()
            response = {"status": "FAIL", "error": repr(error)}
        print(json.dumps(response, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
