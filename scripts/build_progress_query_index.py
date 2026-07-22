#!/usr/bin/env python3
"""Align released causal tracker assets with the adjudicated progress sidecar."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from openpi.training.progress_query_index import build_progress_query_index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "sidecar_dir",
        "manifest",
        "libero_root",
        "proprio",
        "tracked_slots",
        "proposal_track_ids",
        "gt_assignments",
        "cohort_exclusions",
        "output_dir",
    ):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    args = parser.parse_args()
    index = build_progress_query_index(
        sidecar_dir=args.sidecar_dir,
        manifest_path=args.manifest,
        libero_root=args.libero_root,
        proprio_path=args.proprio,
        tracked_slots_path=args.tracked_slots,
        proposal_track_ids_path=args.proposal_track_ids,
        gt_assignments_path=args.gt_assignments,
        cohort_exclusions_path=args.cohort_exclusions,
        output_dir=args.output_dir,
    )
    print(json.dumps(index.report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
