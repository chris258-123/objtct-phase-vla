#!/usr/bin/env python3
"""Measure direct object-ID alignment between LIBERO+ boxes and segmentations."""

import argparse
import json

import numpy as np

from openpi.training.libero_plus import LiberoPlusDataset
from openpi.training.libero_plus import LiberoPlusIndex


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True)
    parser.add_argument("--max-samples", type=int, default=2048, help="0 audits every indexed frame")
    args = parser.parse_args()
    index = LiberoPlusIndex.load(args.index)
    dataset = LiberoPlusDataset(index, max_objects=32)
    if args.max_samples == 0 or args.max_samples >= len(index):
        indices = np.arange(len(index))
    else:
        indices = np.linspace(0, len(index) - 1, args.max_samples, dtype=np.int64)

    counts: dict[str, dict[str, int]] = {}
    for sample_index in indices:
        sample = dataset[int(sample_index)]
        suite = index[int(sample_index)].suite
        suite_counts = counts.setdefault(
            suite,
            {"annotated": 0, "direct_id": 0, "relevant": 0, "relevant_direct_id": 0},
        )
        annotated = sample["object_masks"]
        direct_id = sample["object_mask_valid"]
        relevant = annotated & sample["object_relevance"]
        suite_counts["annotated"] += int(np.sum(annotated))
        suite_counts["direct_id"] += int(np.sum(direct_id))
        suite_counts["relevant"] += int(np.sum(relevant))
        suite_counts["relevant_direct_id"] += int(np.sum(direct_id & relevant))

    total = {key: sum(suite[key] for suite in counts.values()) for key in next(iter(counts.values()))}
    counts["overall"] = total
    report = {
        name: {
            **values,
            "coverage": values["direct_id"] / max(values["annotated"], 1),
            "relevant_coverage": values["relevant_direct_id"] / max(values["relevant"], 1),
        }
        for name, values in counts.items()
    }
    print(json.dumps({"samples": len(indices), "coverage": report}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
