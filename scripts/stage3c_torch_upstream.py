"""Run detector, Phase Query, and Router in the Blackwell-compatible PyTorch environment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch


MAX_SLOTS = 16


class UpstreamRunner:
    def __init__(self, args: argparse.Namespace) -> None:
        sys.path.insert(0, str(args.phase_code_dir))
        sys.path.insert(0, str(args.proposal_code_dir))
        from learned_proposal_ops import IMAGE_SIZE, xyxy_to_geometry
        from learned_visual_slot_ops import pool_proposals
        from train_learned_slot_router import LearnedProposalRouter, masked_probabilities
        from train_proposal_detector import create_model
        from train_visual import PhaseQueryClassifier

        self.args = args
        self.image_size = IMAGE_SIZE
        self.xyxy_to_geometry = xyxy_to_geometry
        self.pool_proposals = pool_proposals
        self.masked_probabilities = masked_probabilities
        self.device = torch.device("cuda")
        self.language = np.asarray(np.load(args.language_features), dtype=np.float32)

        detector_payload = torch.load(args.detector_checkpoint, map_location="cpu", weights_only=False)
        self.detector = create_model()
        self.detector.load_state_dict(detector_payload["state_dict"], strict=True)
        self.detector.to(self.device).eval()

        self.phase_model = None
        self.phase_temperature = None
        if args.condition == "predicted":
            phase_payload = torch.load(args.phase_checkpoint, map_location="cpu", weights_only=False)
            normalization = phase_payload["normalization"]
            self.phase_model = PhaseQueryClassifier(
                torch.from_numpy(normalization["visual_mean"])[None, None],
                torch.from_numpy(normalization["visual_std"])[None, None],
                torch.from_numpy(normalization["proprio_mean"])[None],
                torch.from_numpy(normalization["proprio_std"])[None],
                phase_payload["model_config"]["proprio_dim"],
                phase_payload["model_config"]["history"],
                phase_payload["model_config"]["use_language"],
            )
            self.phase_model.load_state_dict(phase_payload["state_dict"], strict=True)
            self.phase_model.to(self.device).eval()
            self.phase_temperature = float(phase_payload["temperature"])

        router_payload = torch.load(args.router_checkpoint, map_location="cpu", weights_only=False)
        self.router_model = LearnedProposalRouter(**router_payload["model_config"])
        self.router_model.load_state_dict(router_payload["state_dict"], strict=True)
        self.router_model.to(self.device).eval()

    def run(self, input_path: Path, output_path: Path) -> None:
        with np.load(input_path, allow_pickle=False) as inputs:
            current_base = inputs["current_base"]
            visual_history = inputs["visual_history"].astype(np.float32)
            state_histories = inputs["state_histories"].astype(np.float32)
            task_indices = inputs["task_indices"].astype(np.int64)
            patch_tokens = inputs["patch_tokens"].astype(np.float32)

        detector_start = time.perf_counter()
        with torch.no_grad():
            detector_outputs = self.detector(
                [
                    torch.from_numpy(image.copy()).permute(2, 0, 1).float().div_(255).to(self.device)
                    for image in current_base
                ]
            )
        geometry = np.zeros((len(current_base), MAX_SLOTS, 8), dtype=np.float32)
        mask = np.zeros((len(current_base), MAX_SLOTS), dtype=bool)
        for index, output in enumerate(detector_outputs):
            boxes = output["boxes"][:MAX_SLOTS].detach().cpu().numpy().astype(np.float32)
            scores = output["scores"][:MAX_SLOTS].detach().cpu().numpy().astype(np.float32)
            count = len(boxes)
            geometry[index, :count] = self.xyxy_to_geometry(
                np.clip(boxes / self.image_size, 0, 1), scores
            )
            mask[index, :count] = True
        # Match the float16 serialization boundary used by the training sidecar.
        geometry = geometry.astype(np.float16).astype(np.float32)
        detector_seconds = time.perf_counter() - detector_start
        visual = self.pool_proposals(patch_tokens, geometry, mask).astype(np.float16).astype(np.float32)

        if self.phase_model is not None:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                logits = self.phase_model(
                    torch.from_numpy(visual_history).to(self.device),
                    torch.from_numpy(state_histories).to(self.device),
                    torch.from_numpy(self.language[task_indices]).to(self.device),
                ).float().cpu().numpy()
            scaled = logits.astype(np.float64) / self.phase_temperature
            scaled -= scaled.max(axis=1, keepdims=True)
            phase = np.exp(scaled)
            phase /= phase.sum(axis=1, keepdims=True)
            phase = phase.astype(np.float16).astype(np.float32)
            router_phase = phase
        else:
            phase = np.full((len(current_base), 4), 0.25, dtype=np.float32)
            router_phase = np.zeros_like(phase)

        with torch.no_grad():
            mask_tensor = torch.from_numpy(mask).to(self.device)
            router_logits = self.router_model(
                torch.from_numpy(self.language[task_indices]).to(self.device),
                torch.from_numpy(router_phase).to(self.device),
                torch.from_numpy(visual).to(self.device),
                torch.from_numpy(geometry).to(self.device),
                mask_tensor,
            )
            router = self.masked_probabilities(router_logits, mask_tensor).cpu().numpy()
        router = router.astype(np.float16).astype(np.float32)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            output_path,
            geometry=geometry,
            mask=mask,
            visual=visual,
            phase=phase.astype(np.float32),
            router=router,
            detector_seconds=np.asarray(detector_seconds, dtype=np.float64),
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    for name in (
        "input",
        "output",
        "language_features",
        "phase_checkpoint",
        "detector_checkpoint",
        "router_checkpoint",
        "phase_code_dir",
        "proposal_code_dir",
    ):
        parser.add_argument("--" + name.replace("_", "-"), type=Path)
    parser.add_argument("--condition", choices=("predicted", "no_phase"), default="predicted")
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    required = (
        args.language_features,
        args.phase_checkpoint,
        args.detector_checkpoint,
        args.router_checkpoint,
        args.phase_code_dir,
        args.proposal_code_dir,
    )
    if any(value is None for value in required):
        parser.error("model and code paths are required")
    if not args.worker and (args.input is None or args.output is None):
        parser.error("--input and --output are required outside worker mode")
    return args


def worker_loop(runner: UpstreamRunner) -> None:
    print(json.dumps({"status": "READY"}), flush=True)
    for line in sys.stdin:
        try:
            request = json.loads(line)
            started = time.perf_counter()
            runner.run(Path(request["input"]), Path(request["output"]))
            response = {"status": "PASS", "wall_seconds": time.perf_counter() - started}
        except Exception as exc:
            response = {"status": "FAIL", "error": repr(exc)}
        print(json.dumps(response, sort_keys=True), flush=True)


def main() -> None:
    args = parse_args()
    runner = UpstreamRunner(args)
    if args.worker:
        worker_loop(runner)
    else:
        runner.run(args.input, args.output)


if __name__ == "__main__":
    main()
