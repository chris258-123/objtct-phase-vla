"""Run the frozen Phase Query without Object or Router dependencies."""

from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch


class PhaseQueryRunner:
    def __init__(self, args: argparse.Namespace) -> None:
        sys.path.insert(0, str(args.phase_code_dir))
        from train_visual import PhaseQueryClassifier

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.language = np.asarray(np.load(args.language_features), dtype=np.float32)
        payload = torch.load(args.phase_checkpoint, map_location="cpu", weights_only=False)
        normalization = payload["normalization"]
        self.model = PhaseQueryClassifier(
            torch.from_numpy(normalization["visual_mean"])[None, None],
            torch.from_numpy(normalization["visual_std"])[None, None],
            torch.from_numpy(normalization["proprio_mean"])[None],
            torch.from_numpy(normalization["proprio_std"])[None],
            payload["model_config"]["proprio_dim"],
            payload["model_config"]["history"],
            payload["model_config"]["use_language"],
        )
        self.model.load_state_dict(payload["state_dict"], strict=True)
        self.model.to(self.device).eval()
        self.temperature = float(payload["temperature"])

    def run(self, input_path: Path, output_path: Path) -> None:
        with np.load(input_path, allow_pickle=False) as inputs:
            visual = inputs["visual_history"].astype(np.float32)
            proprio = inputs["state_histories"].astype(np.float32)
            task_indices = inputs["task_indices"].astype(np.int64)
        if visual.ndim != 4 or visual.shape[1:] != (8, 2, 2048):
            raise ValueError(f"Unexpected visual history shape: {visual.shape}")
        if proprio.shape != (len(visual), 8, 8):
            raise ValueError(f"Unexpected proprio history shape: {proprio.shape}")
        if np.any(task_indices < 0) or np.any(task_indices >= len(self.language)):
            raise ValueError("Task index is outside the frozen language table")

        autocast = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if self.device.type == "cuda"
            else contextlib.nullcontext()
        )
        with torch.no_grad(), autocast:
            logits = self.model(
                torch.from_numpy(visual).to(self.device),
                torch.from_numpy(proprio).to(self.device),
                torch.from_numpy(self.language[task_indices]).to(self.device),
            ).float().cpu().numpy()
        scaled = logits.astype(np.float64) / self.temperature
        scaled -= scaled.max(axis=1, keepdims=True)
        phase = np.exp(scaled)
        phase /= phase.sum(axis=1, keepdims=True)
        # Preserve the float16 boundary used by the released Phase sidecar.
        phase = phase.astype(np.float16).astype(np.float32)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(output_path, phase=phase, logits=logits.astype(np.float32))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    for name in ("input", "output", "language_features", "phase_checkpoint", "phase_code_dir"):
        parser.add_argument("--" + name.replace("_", "-"), type=Path)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    required = (args.language_features, args.phase_checkpoint, args.phase_code_dir)
    if any(value is None for value in required):
        parser.error("Phase model paths are required")
    if not args.worker and (args.input is None or args.output is None):
        parser.error("--input and --output are required outside worker mode")
    return args


def worker_loop(runner: PhaseQueryRunner) -> None:
    print(json.dumps({"status": "READY", "device": str(runner.device)}), flush=True)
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
    runner = PhaseQueryRunner(args)
    if args.worker:
        worker_loop(runner)
    else:
        runner.run(args.input, args.output)


if __name__ == "__main__":
    main()
