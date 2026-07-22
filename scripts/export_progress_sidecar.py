#!/usr/bin/env python3
"""Export the audited progress sidecar from the 1330-episode adjudicated manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from openpi.training.progress_sidecar import build_progress_sidecar


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--libero-root", type=Path, required=True)
    parser.add_argument("--aliases", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    sidecar = build_progress_sidecar(
        manifest_path=args.manifest,
        libero_root=args.libero_root,
        aliases_path=args.aliases,
        output_dir=args.output_dir,
    )
    print(json.dumps(sidecar.report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
