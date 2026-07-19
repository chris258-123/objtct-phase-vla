#!/usr/bin/env python3
"""Build and validate a lazy LIBERO+ frame index."""

import argparse
import json

from openpi.training.libero_plus import build_index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--action-horizon", type=int, default=10)
    parser.add_argument("--history-frames", type=int, default=3)
    parser.add_argument("--max-objects", type=int, default=32)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()
    index = build_index(
        args.root,
        args.output,
        action_horizon=args.action_horizon,
        history_frames=args.history_frames,
        max_objects=args.max_objects,
        stride=args.stride,
    )
    print(
        json.dumps(
            {
                "entries": len(index),
                "root": index.root,
                "action_horizon": index.action_horizon,
                "history_frames": index.history_frames,
                "max_objects": index.max_objects,
                "stride": index.stride,
                "source_fingerprint": index.source_fingerprint,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
