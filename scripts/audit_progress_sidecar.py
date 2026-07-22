#!/usr/bin/env python3
"""Independently load and audit a released progress sidecar."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from openpi.training.progress_sidecar import audit_progress_sidecar


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sidecar-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit_progress_sidecar(args.sidecar_dir), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
