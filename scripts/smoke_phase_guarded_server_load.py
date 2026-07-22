"""Validate the selected guarded adapter through the formal server load path."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import jax
from serve_phase_guarded_formal import create_guarded_policy
from serve_phase_guarded_formal import load_selected_manifest

from openpi.training import config as config_lib


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--selection-manifest", type=Path, required=True)
    parser.add_argument("--selection-manifest-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    selection = load_selected_manifest(
        SimpleNamespace(
            selection_manifest=args.selection_manifest,
            selection_manifest_sha256=args.selection_manifest_sha256,
            adapter=args.adapter,
        )
    )
    config = config_lib.get_config("phase_guarded_pi05_libero_matched_flow")
    policy, adapter_fingerprint, frozen_fingerprint = create_guarded_policy(
        config, args.checkpoint_dir, selection
    )
    report = {
        "status": "PASS",
        "scope": "PHASE_GUARDED_FORMAL_SERVER_LOAD_NO_ROLLOUT",
        "device": [str(device) for device in jax.devices()],
        "checkpoint_dir": str(args.checkpoint_dir.resolve()),
        "adapter": str(args.adapter.resolve()),
        "adapter_fingerprint": adapter_fingerprint,
        "frozen_fingerprint": frozen_fingerprint,
        "policy_metadata": policy.metadata,
        "rollouts_run": 0,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
