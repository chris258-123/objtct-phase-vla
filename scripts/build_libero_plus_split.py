#!/usr/bin/env python3
"""Build the preregistered LIBERO+ demo split and evaluation manifest."""

import argparse
import json

from openpi.training.libero_plus import build_split_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.10)
    parser.add_argument("--evaluation-size", type=int, default=512)
    args = parser.parse_args()
    manifest = build_split_manifest(
        args.index,
        args.output,
        seed=args.seed,
        validation_fraction=args.validation_fraction,
        evaluation_size=args.evaluation_size,
    )
    print(
        json.dumps(
            {
                "evaluation_fingerprint": manifest.evaluation_fingerprint,
                "evaluation_windows": manifest.evaluation_window_count,
                "index_sha256": manifest.index_sha256,
                "manifest_fingerprint": manifest.manifest_fingerprint,
                "strata": len(manifest.strata),
                "train_demos": manifest.train_demo_count,
                "train_windows": manifest.train_window_count,
                "validation_demos": manifest.validation_demo_count,
                "validation_windows": manifest.validation_window_count,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
