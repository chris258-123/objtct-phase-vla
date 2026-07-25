"""Build a fully audited object-address routing dataset from LIBERO+ metadata."""

from __future__ import annotations

import argparse
from collections import Counter
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
from object_progress_orientation import FLIP_CONTRACT
from object_progress_orientation import OPENPI_VIEW_NAMES
from object_progress_orientation import ORIENTATION
from object_progress_orientation import SOURCE_VIEW_NAMES
from object_progress_orientation import VIEW_MAPPING
from object_progress_orientation import flip_geometry
from object_progress_orientation import orientation_fields

ROLE_NAMES = ("primary", "goal", "gripper", "fixture")
MAX_SLOTS = 16


ALIASES = {
    "alphabet soup": "alphabet soup",
    "yellow and white mug": "white yellow mug",
    "white mug": "porcelain mug",
    "cream cheese box": "cream cheese",
    "wine bottle": "bottle",
    "black bowl": "bowl",
    "book": "black book",
    "stove knob": "stove",
    "microwave door": "microwave",
    "cabinet bottom drawer": "bottom drawer",
    "middle cabinet drawer": "middle drawer",
    "top drawer interior": "top drawer",
    "back compartment of the caddy": "desk caddy",
    "front of the stove": "stove",
    "right of the plate": "plate",
    "top of cabinet": "cabinet",
}


def normalize_name(value: str) -> str:
    value = value.lower().replace("_", " ").replace("-", " ")
    value = re.sub(r"\s+\d+$", "", value)
    return re.sub(r"\s+", " ", value).strip()


def instance_name(value: str) -> str:
    value = value.lower().replace("_", " ").replace("-", " ")
    return re.sub(r"\s+", " ", value).strip()


def canonical_name(value: str) -> str:
    normalized = normalize_name(value)
    return ALIASES.get(normalized, normalized)


def _tokens(value: str) -> set[str]:
    return {token for token in canonical_name(value).split() if token not in {"the", "of", "a"}}


def _initial_x(candidate: str, frame_boxes: list[dict[str, Any]]) -> float:
    for boxes in frame_boxes:
        if candidate in boxes:
            return float(boxes[candidate][1][0])
    return 0.5


def resolve_candidate(
    query: str,
    candidates: list[str],
    task_nouns: list[str],
    frame_boxes: list[dict[str, Any]],
    *,
    fallback: str | None = None,
) -> str:
    normalized_query = normalize_name(query)
    if normalized_query in {"open position", "closed position"}:
        if fallback is None:
            raise ValueError(f"{query!r} requires an object fallback")
        normalized_query = normalize_name(fallback)

    task_instances = {instance_name(noun) for noun in task_nouns}
    relevant = {candidate for candidate in candidates if instance_name(candidate) in task_instances}
    pool = sorted(relevant or set(candidates))
    direction = None
    if normalized_query.startswith("left "):
        direction = "left"
        normalized_query = normalized_query[5:]
    elif normalized_query.startswith("right "):
        direction = "right"
        normalized_query = normalized_query[6:]
    query_key = canonical_name(normalized_query)

    exact = [candidate for candidate in pool if canonical_name(candidate) == query_key]
    if direction and exact:
        ordered = sorted(exact, key=lambda name: _initial_x(name, frame_boxes))
        return ordered[0] if direction == "left" else ordered[-1]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        raise ValueError(f"Ambiguous exact mapping {query!r}: {exact}")

    query_tokens = _tokens(query_key)
    scored = []
    for candidate in pool:
        candidate_key = canonical_name(candidate)
        candidate_tokens = _tokens(candidate_key)
        overlap = len(query_tokens & candidate_tokens)
        union = len(query_tokens | candidate_tokens)
        score = overlap / max(union, 1)
        if query_key in candidate_key or candidate_key in query_key:
            score += 1.0
        scored.append((score, candidate))
    scored.sort(reverse=True)
    if not scored or scored[0][0] <= 0:
        raise ValueError(f"No candidate mapping for {query!r} in {pool}")
    if len(scored) > 1 and np.isclose(scored[0][0], scored[1][0]):
        raise ValueError(f"Ambiguous fuzzy mapping {query!r}: {scored[:3]}")
    return scored[0][1]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase-manifest", type=Path, required=True)
    parser.add_argument("--proprio-dataset", type=Path, required=True)
    parser.add_argument("--libero-root", type=Path, required=True)
    parser.add_argument("--output-dataset", type=Path, required=True)
    parser.add_argument("--output-report", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = json.loads(args.phase_manifest.read_text(encoding="utf-8"))
    proprio = np.load(args.proprio_dataset, allow_pickle=False)
    expected_hash = str(proprio["manifest_sha256"])
    if manifest["manifest_sha256"] != expected_hash:
        raise ValueError("Phase manifest and proprio dataset hashes differ")
    items = {item["episode"]: item for item in manifest["items"] if item["training_eligible"]}
    episode_names = [str(value) for value in proprio["episode_names"]]
    if set(items) != set(episode_names):
        raise ValueError("Eligible manifest episodes do not match proprio episode rows")

    row_count = len(proprio["labels"])
    slot_name_ids = np.full((row_count, MAX_SLOTS), -1, dtype=np.int16)
    geometry = np.zeros((row_count, MAX_SLOTS, 8), dtype=np.float16)
    slot_mask = np.zeros((row_count, MAX_SLOTS), dtype=bool)
    targets = np.zeros((row_count, MAX_SLOTS), dtype=bool)
    role_targets = np.zeros((row_count, len(ROLE_NAMES), MAX_SLOTS), dtype=bool)
    slot_names: list[str] = []
    slot_name_to_id: dict[str, int] = {}
    mapping_audit: dict[tuple[str, str, str], Counter] = defaultdict(Counter)
    errors: list[dict[str, Any]] = []
    slot_count_histogram = Counter()
    target_count_histogram = Counter()
    role_histogram = Counter()

    episode_indices = proprio["episode_indices"]
    episode_row_ranges = {}
    for episode_index, episode_name in enumerate(episode_names):
        rows = np.flatnonzero(episode_indices == episode_index)
        if not len(rows) or not np.array_equal(rows, np.arange(rows[0], rows[-1] + 1)):
            raise ValueError(f"Non-contiguous rows for {episode_name}")
        episode_row_ranges[episode_name] = (int(rows[0]), int(rows[-1] + 1))

    items_by_suite: dict[str, list[dict]] = defaultdict(list)
    for item in items.values():
        items_by_suite[item["suite"]].append(item)

    for suite, suite_items in sorted(items_by_suite.items()):
        metadata_path = args.libero_root / suite / "metainfo.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        for item in sorted(suite_items, key=lambda value: value["episode"]):
            episode = item["episode"]
            row_start, row_end = episode_row_ranges[episode]
            try:
                annotation = json.loads(Path(item["annotation_path"]).read_text(encoding="utf-8"))
                demo = metadata[item["task_name"]][item["demo_key"]]
                frame_boxes = demo["exo_boxes"]
                if len(frame_boxes) != row_end - row_start:
                    raise ValueError(f"frame count {len(frame_boxes)} != proprio rows {row_end - row_start}")
                if len(annotation["frame_labels"]["primitive_ids"]) != len(frame_boxes):
                    raise ValueError("annotation frame count mismatch")
                candidates = sorted({name for boxes in frame_boxes for name in boxes})
                if not candidates or len(candidates) > MAX_SLOTS:
                    raise ValueError(f"candidate count {len(candidates)} outside 1..{MAX_SLOTS}")
                slot_count_histogram[len(candidates)] += 1
                candidate_to_slot = {name: index for index, name in enumerate(candidates)}
                for slot, name in enumerate(candidates):
                    if name not in slot_name_to_id:
                        slot_name_to_id[name] = len(slot_names)
                        slot_names.append(name)
                    slot_name_ids[row_start:row_end, slot] = slot_name_to_id[name]
                    slot_mask[row_start:row_end, slot] = True

                task_nouns = list(demo["task_nouns"])
                plan_by_id = {step["primitive_id"]: step for step in annotation["plan"]}
                primitive_targets = {}
                for primitive_id, step in plan_by_id.items():
                    resolved_by_role = {}
                    for role in step["routing_roles"]:
                        if role == "gripper":
                            resolved = resolve_candidate("robot", candidates, task_nouns, frame_boxes)
                        elif role in {"primary", "fixture"}:
                            resolved = resolve_candidate(step["object_name"], candidates, task_nouns, frame_boxes)
                        elif role == "goal":
                            resolved = resolve_candidate(
                                step["destination_name"],
                                candidates,
                                task_nouns,
                                frame_boxes,
                                fallback=step["object_name"],
                            )
                        else:
                            raise ValueError(f"unknown routing role {role}")
                        resolved_by_role[role] = resolved
                        mapping_audit[
                            (
                                item["task_name"],
                                role,
                                step["object_name" if role in {"primary", "fixture"} else "destination_name"]
                                if role != "gripper"
                                else "robot",
                            )
                        ][resolved] += 1
                    primitive_targets[primitive_id] = resolved_by_role

                previous_centers = dict.fromkeys(candidates)
                primitive_ids = annotation["frame_labels"]["primitive_ids"]
                for offset, boxes in enumerate(frame_boxes):
                    row = row_start + offset
                    for slot, name in enumerate(candidates):
                        entry = boxes.get(name)
                        if entry is None:
                            previous_centers[name] = None
                            continue
                        cx, cy, width, height = map(float, entry[1])
                        previous = previous_centers[name]
                        dx, dy = (0.0, 0.0) if previous is None else (cx - previous[0], cy - previous[1])
                        geometry[row, slot] = (cx, cy, width, height, width * height, 1.0, dx, dy)
                        previous_centers[name] = (cx, cy)
                    resolved_by_role = primitive_targets[primitive_ids[offset]]
                    for role, name in resolved_by_role.items():
                        slot = candidate_to_slot[name]
                        targets[row, slot] = True
                        role_targets[row, ROLE_NAMES.index(role), slot] = True
                        role_histogram[role] += 1
                    count = int(targets[row].sum())
                    if count == 0:
                        raise ValueError(f"empty target at frame {offset}")
                    target_count_histogram[count] += 1
            except Exception as exc:
                errors.append({"episode": episode, "error": str(exc)})

        del metadata

    mapping_records = [
        {
            "task": task,
            "role": role,
            "source_name": source,
            "resolved_counts": dict(sorted(counts.items())),
        }
        for (task, role, source), counts in sorted(mapping_audit.items())
    ]
    ambiguous_records = [record for record in mapping_records if len(record["resolved_counts"]) != 1]
    report = {
        **orientation_fields(),
        "status": "PASS" if not errors and not ambiguous_records else "FAIL",
        "phase_manifest_sha256": expected_hash,
        "eligible_episodes": len(episode_names),
        "rows": row_count,
        "certain_rows": int((~proprio["uncertainty_mask"]).sum()),
        "max_slots": MAX_SLOTS,
        "slot_vocabulary_size": len(slot_names),
        "slot_names": slot_names,
        "slot_count_histogram": dict(sorted(slot_count_histogram.items())),
        "target_count_histogram": dict(sorted(target_count_histogram.items())),
        "role_histogram": dict(sorted(role_histogram.items())),
        "mapping_records": mapping_records,
        "ambiguous_mapping_records": ambiguous_records,
        "errors": errors,
    }
    write_json_atomic(args.output_report, report)
    if report["status"] != "PASS":
        print(json.dumps(report, indent=2))
        raise SystemExit(1)

    geometry = flip_geometry(geometry).astype(np.float16)
    if geometry.shape != (row_count, MAX_SLOTS, 8) or not np.isfinite(geometry).all():
        raise ValueError("Flipped router geometry is not finite or has the wrong shape")
    args.output_dataset.parent.mkdir(parents=True, exist_ok=True)
    temporary_dataset = args.output_dataset.with_suffix(".npz.tmp")
    with temporary_dataset.open("wb") as handle:
        np.savez_compressed(
            handle,
            manifest_sha256=np.asarray(expected_hash),
            slot_name_ids=slot_name_ids,
            geometry=geometry,
            slot_mask=slot_mask,
            targets=targets,
            role_targets=role_targets,
            slot_names=np.asarray(slot_names),
            role_names=np.asarray(ROLE_NAMES),
            orientation=np.asarray(ORIENTATION),
            flip_contract_json=np.asarray(json.dumps(FLIP_CONTRACT, sort_keys=True)),
            future_frame_inputs=np.asarray(0, dtype=np.bool_),
            source_views_json=np.asarray(json.dumps(SOURCE_VIEW_NAMES)),
            openpi_views_json=np.asarray(json.dumps(OPENPI_VIEW_NAMES)),
            view_mapping_json=np.asarray(json.dumps(VIEW_MAPPING, sort_keys=True)),
        )
    temporary_dataset.replace(args.output_dataset)
    report["dataset"] = str(args.output_dataset)
    report["dataset_sha256"] = sha256_file(args.output_dataset)
    write_json_atomic(args.output_report, report)
    print(json.dumps({key: report[key] for key in report if key not in {"mapping_records", "slot_names"}}, indent=2))


if __name__ == "__main__":
    main()
