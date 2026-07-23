#!/usr/bin/env python3
"""Build the human-final progress manifest from the trusted 1330/113 base release."""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any

EXPECTED_TOTAL = 1_443
EXPECTED_BASE_ACCEPTED = 1_330
EXPECTED_HUMAN_ITEMS = 113
MANIFEST_FORMAT = "human_final_progress_manifest_v1"
FINALIZATION_FORMAT = "phase_manual_annotation_finalization_report_v1"
HUMAN_PIPELINE = "phase_manual_annotation_113_v1"
HUMAN_VLM = "none_human_only"

_ANNOTATION_KEYS = {
    "schema_version",
    "episode_id",
    "task_name",
    "source",
    "plan",
    "segments",
    "frame_labels",
    "quality",
    "provenance",
}
_SOURCE_KEYS = {"hdf5_path", "demo_key", "fps", "num_frames"}
_PLAN_KEYS = {
    "primitive_id",
    "primitive_type",
    "label",
    "phase",
    "routing_roles",
    "object_name",
    "destination_name",
    "skill_id",
}
_SEGMENT_KEYS = {
    "segment_id",
    "primitive_id",
    "primitive_label",
    "phase",
    "routing_roles",
    "start",
    "end",
    "confidence",
}
_BOUNDARY_KEYS = {"frame", "source", "confidence", "uncertainty_radius"}
_FRAME_LABEL_KEYS = {"primitive_ids", "phases", "routing_roles", "uncertainty_mask"}
_PHASES = {"approach", "engage", "manipulate", "complete"}
_ROLES = {"primary", "goal", "fixture", "gripper"}
_SHA256 = re.compile(r"[0-9a-f]{64}")


class ManifestValidationError(ValueError):
    """Raised when a human-final manifest gate fails."""


def _require(condition: bool, message: str) -> None:  # noqa: FBT001
    if not condition:
        raise ManifestValidationError(message)


def _read_json(path: Path, label: str) -> dict[str, Any]:
    _require(path.is_file(), f"Missing {label}: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ManifestValidationError(f"Invalid JSON for {label}: {path}: {error}") from error
    _require(isinstance(payload, dict), f"{label} must be a JSON object")
    return payload


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_bytes(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()


def _episode_key(suite: Any, episode_id: Any, label: str) -> str:
    _require(isinstance(suite, str) and suite, f"{label}.suite must be a non-empty string")
    _require(
        isinstance(episode_id, int) and not isinstance(episode_id, bool) and episode_id >= 0,
        f"{label}.episode_id must be a non-negative integer",
    )
    return f"{suite}/{episode_id:04d}"


def _resolve_output(report_path: Path, output: Any, episode: str) -> Path:
    _require(isinstance(output, str) and output, f"{episode} has no finalized output")
    path = Path(output).expanduser()
    if not path.is_absolute():
        path = report_path.parent / path
    path = path.resolve()
    _require(path.is_file(), f"{episode} finalized output does not exist: {path}")
    return path


def _validate_base_manifest(manifest: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], set[str]]:
    episodes = manifest.get("episodes")
    _require(isinstance(episodes, list) and len(episodes) == EXPECTED_TOTAL, "Base manifest must have 1443 rows")
    _require(
        {
            "total": manifest.get("total"),
            "training_eligible": manifest.get("training_eligible"),
            "excluded": manifest.get("excluded"),
            "unresolved_review": manifest.get("unresolved_review"),
        }
        == {
            "total": EXPECTED_TOTAL,
            "training_eligible": EXPECTED_BASE_ACCEPTED,
            "excluded": EXPECTED_HUMAN_ITEMS,
            "unresolved_review": 0,
        },
        "Base manifest must be the trusted 1443/1330/113 release",
    )
    indexed: dict[str, dict[str, Any]] = {}
    rejected: set[str] = set()
    statuses: Counter[str] = Counter()
    for index, episode in enumerate(episodes):
        _require(isinstance(episode, dict), f"Base episodes[{index}] must be an object")
        key = _episode_key(episode.get("suite"), episode.get("episode_id"), f"Base episodes[{index}]")
        _require(key not in indexed, f"Duplicate base episode: {key}")
        eligible = episode.get("training_eligible")
        final_status = episode.get("final_status")
        _require(isinstance(eligible, bool), f"{key} training_eligible must be boolean")
        _require(final_status in {"accepted", "rejected"}, f"{key} final_status is invalid")
        _require(eligible == (final_status == "accepted"), f"{key} eligibility conflicts with final_status")
        annotation = episode.get("annotation")
        if eligible:
            _require(
                isinstance(annotation, str) and Path(annotation).is_absolute(), f"{key} annotation path is invalid"
            )
            _require(Path(annotation).is_file(), f"{key} base annotation does not exist: {annotation}")
        else:
            _require(
                annotation is None or (isinstance(annotation, str) and Path(annotation).is_absolute()),
                f"{key} rejected annotation path is invalid",
            )
            if isinstance(annotation, str):
                _require(Path(annotation).is_file(), f"{key} base annotation does not exist: {annotation}")
        indexed[key] = episode
        statuses[final_status] += 1
        if not eligible:
            _require(episode.get("status") == "rejected", f"{key} excluded base row is not rejected")
            rejected.add(key)
    _require(len(rejected) == EXPECTED_HUMAN_ITEMS, "Base manifest rejected identity count is not 113")
    _require(manifest.get("quality_counts") == dict(statuses), "Base manifest quality_counts is inconsistent")
    return indexed, rejected


def _validate_roles(value: Any, label: str) -> None:
    _require(isinstance(value, list) and value, f"{label} must be a non-empty list")
    _require(all(isinstance(role, str) and role in _ROLES for role in value), f"{label} has an invalid role")
    _require(len(value) == len(set(value)), f"{label} has duplicate roles")


def _validate_boundary(value: Any, label: str) -> int:
    _require(isinstance(value, dict) and set(value) == _BOUNDARY_KEYS, f"{label} schema is not exact")
    frame = value["frame"]
    _require(isinstance(frame, int) and not isinstance(frame, bool), f"{label}.frame must be an integer")
    _require(isinstance(value["source"], str) and value["source"], f"{label}.source is invalid")
    confidence = value["confidence"]
    _require(
        isinstance(confidence, int | float) and not isinstance(confidence, bool) and 0 <= float(confidence) <= 1,
        f"{label}.confidence is invalid",
    )
    radius = value["uncertainty_radius"]
    _require(
        isinstance(radius, int) and not isinstance(radius, bool) and radius >= 0,
        f"{label}.uncertainty_radius is invalid",
    )
    return frame


def _validate_human_annotation(
    annotation: dict[str, Any],
    *,
    episode: str,
    suite: str,
    episode_id: int,
    base_annotation: dict[str, Any],
) -> None:
    label = f"Human annotation {episode}"
    _require(set(annotation) == _ANNOTATION_KEYS, f"{label} schema is not exact")
    _require(annotation["schema_version"] == "2.2", f"{label} schema_version must be 2.2")
    _require(annotation["episode_id"] == episode_id, f"{label} episode_id mismatch")
    _require(
        {
            "episode_id": annotation["episode_id"],
            "task_name": annotation["task_name"],
            "source": annotation["source"],
        }
        == {
            "episode_id": base_annotation.get("episode_id"),
            "task_name": base_annotation.get("task_name"),
            "source": base_annotation.get("source"),
        },
        f"{label} source identity differs from the trusted base episode",
    )
    source = annotation["source"]
    _require(isinstance(source, dict) and set(source) == _SOURCE_KEYS, f"{label} source schema is not exact")
    _require(
        isinstance(source["hdf5_path"], str)
        and Path(source["hdf5_path"]).is_absolute()
        and f"/{suite}/" in source["hdf5_path"].replace("\\", "/"),
        f"{label} hdf5_path identity is invalid",
    )
    _require(
        isinstance(source["demo_key"], str) and re.fullmatch(r"demo_\d+", source["demo_key"]) is not None,
        f"{label} demo_key is invalid",
    )
    _require(
        isinstance(source["fps"], int | float) and not isinstance(source["fps"], bool) and float(source["fps"]) > 0,
        f"{label} fps is invalid",
    )
    num_frames = source["num_frames"]
    _require(
        isinstance(num_frames, int) and not isinstance(num_frames, bool) and num_frames > 0,
        f"{label} num_frames is invalid",
    )

    plan = annotation["plan"]
    _require(isinstance(plan, list) and plan, f"{label} plan must be non-empty")
    plan_by_id: dict[str, dict[str, Any]] = {}
    for index, primitive in enumerate(plan):
        primitive_label = f"{label} plan[{index}]"
        _require(isinstance(primitive, dict) and set(primitive) == _PLAN_KEYS, f"{primitive_label} schema is not exact")
        primitive_id = primitive["primitive_id"]
        _require(isinstance(primitive_id, str) and primitive_id, f"{primitive_label}.primitive_id is invalid")
        _require(primitive_id not in plan_by_id, f"{label} has duplicate primitive_id {primitive_id}")
        _require(
            isinstance(primitive["primitive_type"], str) and primitive["primitive_type"],
            f"{primitive_label}.primitive_type is invalid",
        )
        _require(isinstance(primitive["label"], str) and primitive["label"], f"{primitive_label}.label is invalid")
        _require(primitive["phase"] in _PHASES, f"{primitive_label}.phase is invalid")
        _validate_roles(primitive["routing_roles"], f"{primitive_label}.routing_roles")
        _require(isinstance(primitive["object_name"], str), f"{primitive_label}.object_name is invalid")
        _require(isinstance(primitive["destination_name"], str), f"{primitive_label}.destination_name is invalid")
        _require(
            isinstance(primitive["skill_id"], int) and not isinstance(primitive["skill_id"], bool),
            f"{primitive_label}.skill_id is invalid",
        )
        plan_by_id[primitive_id] = primitive

    segments = annotation["segments"]
    _require(isinstance(segments, list) and segments, f"{label} segments must be non-empty")
    expected_start = 0
    reconstructed = {"primitive_ids": [], "phases": [], "routing_roles": []}
    uncertainty = [False] * num_frames
    for index, segment in enumerate(segments):
        segment_label = f"{label} segments[{index}]"
        _require(isinstance(segment, dict) and set(segment) == _SEGMENT_KEYS, f"{segment_label} schema is not exact")
        _require(segment["segment_id"] == index, f"{segment_label}.segment_id is not contiguous")
        primitive_id = segment["primitive_id"]
        _require(primitive_id in plan_by_id, f"{segment_label} references an unknown primitive")
        primitive = plan_by_id[primitive_id]
        _require(segment["primitive_label"] == primitive["label"], f"{segment_label} primitive label mismatch")
        _require(segment["phase"] == primitive["phase"], f"{segment_label} phase mismatch")
        _require(segment["routing_roles"] == primitive["routing_roles"], f"{segment_label} routing roles mismatch")
        start = _validate_boundary(segment["start"], f"{segment_label}.start")
        end = _validate_boundary(segment["end"], f"{segment_label}.end")
        _require(start == expected_start and start < end <= num_frames, f"{segment_label} breaks exact frame coverage")
        confidence = segment["confidence"]
        _require(
            isinstance(confidence, int | float) and not isinstance(confidence, bool) and 0 <= float(confidence) <= 1,
            f"{segment_label}.confidence is invalid",
        )
        duration = end - start
        reconstructed["primitive_ids"].extend([primitive_id] * duration)
        reconstructed["phases"].extend([segment["phase"]] * duration)
        reconstructed["routing_roles"].extend([segment["routing_roles"]] * duration)
        if index:
            radius = segment["start"]["uncertainty_radius"]
            for frame in range(max(0, start - radius), min(num_frames, start + radius + 1)):
                uncertainty[frame] = True
        expected_start = end
    _require(expected_start == num_frames, f"{label} segments do not cover all frames")

    labels = annotation["frame_labels"]
    _require(isinstance(labels, dict) and set(labels) == _FRAME_LABEL_KEYS, f"{label} frame_labels schema is not exact")
    for field in _FRAME_LABEL_KEYS:
        _require(
            isinstance(labels[field], list) and len(labels[field]) == num_frames, f"{label} {field} length mismatch"
        )
    for field in ("primitive_ids", "phases", "routing_roles"):
        _require(labels[field] == reconstructed[field], f"{label} frame_labels.{field} differs from segments")
    _require(labels["uncertainty_mask"] == uncertainty, f"{label} uncertainty_mask differs from segment boundaries")

    quality = annotation["quality"]
    _require(
        isinstance(quality, dict)
        and set(quality) == {"status", "confidence", "reasons"}
        and quality["status"] == "review"
        and isinstance(quality["reasons"], list)
        and all(isinstance(reason, str) and reason for reason in quality["reasons"]),
        f"{label} quality schema is invalid",
    )
    provenance = annotation["provenance"]
    _require(
        isinstance(provenance, dict)
        and set(provenance) == {"pipeline_version", "prompt_version", "vlm_model", "request_cache_key"}
        and all(isinstance(value, str) and value for value in provenance.values()),
        f"{label} provenance schema is not exact",
    )
    _require(provenance["pipeline_version"] == HUMAN_PIPELINE, f"{label} pipeline provenance is not human-only")
    _require(provenance["vlm_model"] == HUMAN_VLM, f"{label} VLM provenance is not human-only")


def _validate_exclusion(decision: dict[str, Any], *, episode: str, base_annotation: dict[str, Any]) -> str:
    expected_keys = {"format", "episode", "source", "reviewer", "reason", "draft_revision", "submitted_at"}
    _require(set(decision) == expected_keys, f"Human exclusion {episode} schema is not exact")
    _require(decision["format"] == "phase_manual_exclusion_v1", f"Human exclusion {episode} format mismatch")
    _require(decision["episode"] == episode, f"Human exclusion {episode} identity mismatch")
    _require(decision["source"] == base_annotation.get("source"), f"Human exclusion {episode} source mismatch")
    _require(
        isinstance(decision["reviewer"], str) and decision["reviewer"].strip(),
        f"Human exclusion {episode} reviewer is empty",
    )
    reason = decision["reason"]
    _require(isinstance(reason, str) and reason.strip(), f"Human exclusion {episode} reason is empty")
    _require(
        isinstance(decision["draft_revision"], int)
        and not isinstance(decision["draft_revision"], bool)
        and decision["draft_revision"] >= 0,
        f"Human exclusion {episode} draft_revision is invalid",
    )
    _require(
        isinstance(decision["submitted_at"], str) and decision["submitted_at"],
        f"Human exclusion {episode} submitted_at is invalid",
    )
    return reason.strip()


def build_human_progress_manifest(
    *,
    base_manifest_path: Path,
    finalization_report_path: Path,
    review_root: Path,
    output_path: Path,
) -> dict[str, Any]:
    """Validate the independent human gate and materialize one deterministic manifest."""

    base_manifest_path = base_manifest_path.expanduser().resolve()
    finalization_report_path = finalization_report_path.expanduser().resolve()
    review_root = review_root.expanduser().resolve()
    output_path = output_path.expanduser().resolve()
    _require(
        len({base_manifest_path, finalization_report_path, review_root, output_path}) == 4,
        "Base manifest, finalization report, review root, and output must be distinct",
    )
    _require(not output_path.exists(), f"Refusing to replace existing output: {output_path}")
    base = _read_json(base_manifest_path, "trusted base manifest")
    report = _read_json(finalization_report_path, "human finalization report")
    base_by_key, rejected_keys = _validate_base_manifest(base)
    review_index_path = review_root / "review_index.json"
    review_index = _read_json(review_index_path, "trusted 113-item review index")
    cases = review_index.get("cases")
    _require(
        review_index.get("expected") == EXPECTED_HUMAN_ITEMS
        and review_index.get("ready") == EXPECTED_HUMAN_ITEMS
        and isinstance(cases, list)
        and len(cases) == EXPECTED_HUMAN_ITEMS,
        "Trusted review index is not a complete 113-item source catalog",
    )
    review_episodes = [case.get("episode") for case in cases if isinstance(case, dict)]
    _require(
        len(review_episodes) == len(set(review_episodes)) and set(review_episodes) == rejected_keys,
        "Trusted review index identity set differs from the rejected base episodes",
    )

    _require(report.get("format") == FINALIZATION_FORMAT, "Human finalization report format is invalid")
    _require(report.get("total") == EXPECTED_HUMAN_ITEMS, "Human finalization report total must be 113")
    _require(report.get("complete") is True, "Human finalization report is not complete")
    counts = report.get("counts")
    _require(
        isinstance(counts, dict)
        and set(counts) == {"unstarted", "draft", "completed", "excluded"}
        and counts["unstarted"] == 0
        and counts["draft"] == 0
        and isinstance(counts["completed"], int)
        and not isinstance(counts["completed"], bool)
        and isinstance(counts["excluded"], int)
        and not isinstance(counts["excluded"], bool)
        and counts["completed"] >= 0
        and counts["excluded"] >= 0
        and counts["completed"] + counts["excluded"] == EXPECTED_HUMAN_ITEMS,
        "Human finalization counts must close 113 items with no draft or unstarted rows",
    )
    items = report.get("items")
    _require(isinstance(items, list) and len(items) == EXPECTED_HUMAN_ITEMS, "Human report must contain 113 items")
    item_by_key: dict[str, dict[str, Any]] = {}
    observed: Counter[str] = Counter()
    for index, item in enumerate(items):
        _require(
            isinstance(item, dict) and set(item) == {"episode", "status", "output", "sha256"},
            f"Human report items[{index}] schema is not exact",
        )
        episode = item["episode"]
        _require(
            isinstance(episode, str) and re.fullmatch(r"[^/]+/\d{4}", episode) is not None,
            f"Human report items[{index}] episode is invalid",
        )
        _require(episode not in item_by_key, f"Duplicate human report episode: {episode}")
        _require(item["status"] in {"completed", "excluded"}, f"{episode} has non-final status")
        output = _resolve_output(finalization_report_path, item["output"], episode)
        expected_hash = item["sha256"]
        _require(
            isinstance(expected_hash, str) and _SHA256.fullmatch(expected_hash) is not None,
            f"{episode} output SHA256 is invalid",
        )
        _require(_file_sha256(output) == expected_hash, f"{episode} output SHA256 mismatch")
        item_by_key[episode] = {**item, "_output_path": output}
        observed[item["status"]] += 1
    _require(set(item_by_key) == rejected_keys, "Human report identity set differs from the 113 rejected base episodes")
    _require(
        observed == Counter({"completed": counts["completed"], "excluded": counts["excluded"]}),
        "Human report item statuses disagree with counts",
    )

    output_episodes: list[dict[str, Any]] = []
    for key, base_episode in sorted(base_by_key.items()):
        row = copy.deepcopy(base_episode)
        if key not in rejected_keys:
            annotation_path = Path(row["annotation"]).resolve()
            row["annotation_sha256"] = _file_sha256(annotation_path)
            output_episodes.append(row)
            continue

        item = item_by_key[key]
        output = item["_output_path"]
        payload = _read_json(output, f"human output {key}")
        suite, episode_text = key.split("/")
        source_annotation_path = (
            review_root / "annotations" / suite / f"episode_{int(episode_text):04d}.json"
        ).resolve()
        base_annotation = _read_json(source_annotation_path, f"trusted source annotation {key}")
        _require(
            base_annotation.get("episode_id") == int(episode_text),
            f"Trusted source annotation identity mismatch for {key}",
        )
        original_annotation = row.get("annotation")
        if isinstance(original_annotation, str):
            original_payload = _read_json(Path(original_annotation).resolve(), f"base annotation {key}")
            _require(
                {
                    "episode_id": original_payload.get("episode_id"),
                    "task_name": original_payload.get("task_name"),
                    "source": original_payload.get("source"),
                }
                == {
                    "episode_id": base_annotation.get("episode_id"),
                    "task_name": base_annotation.get("task_name"),
                    "source": base_annotation.get("source"),
                },
                f"Base and trusted source identity differ for {key}",
            )
            row["annotation_sha256"] = _file_sha256(Path(original_annotation).resolve())
        row["trusted_source_annotation"] = str(source_annotation_path)
        row["trusted_source_annotation_sha256"] = _file_sha256(source_annotation_path)
        row["human_finalization_status"] = item["status"]
        row["human_finalization_output"] = str(output)
        row["human_finalization_output_sha256"] = item["sha256"]
        if item["status"] == "completed":
            _validate_human_annotation(
                payload,
                episode=key,
                suite=suite,
                episode_id=int(episode_text),
                base_annotation=base_annotation,
            )
            row.update(
                {
                    "status": "accepted",
                    "training_eligible": True,
                    "annotation": str(output),
                    "annotation_sha256": item["sha256"],
                    "reasons": list(payload["quality"]["reasons"]),
                    "final_status": "accepted",
                }
            )
        else:
            reason = _validate_exclusion(payload, episode=key, base_annotation=base_annotation)
            row.update(
                {
                    "status": "excluded",
                    "training_eligible": False,
                    "reasons": [f"human_exclusion:{reason}"],
                    "final_status": "excluded",
                    "exclusion_reason": reason,
                }
            )
        output_episodes.append(row)

    eligible = sum(item["training_eligible"] is True for item in output_episodes)
    excluded = EXPECTED_TOTAL - eligible
    _require(eligible == EXPECTED_BASE_ACCEPTED + counts["completed"], "Dynamic eligible count is inconsistent")
    _require(excluded == counts["excluded"], "Dynamic excluded count is inconsistent")
    finalization_sha256 = _file_sha256(finalization_report_path)
    manifest = {
        "format_version": MANIFEST_FORMAT,
        "created_at": report.get("updated_at"),
        "scope": "full_remaining_1443_human_final_progress_v1",
        "pipeline_version": "phase_human_final_progress_manifest_v1",
        "source_base_manifest": str(base_manifest_path),
        "source_base_manifest_sha256": _file_sha256(base_manifest_path),
        "trusted_review_index": str(review_index_path.resolve()),
        "trusted_review_index_sha256": _file_sha256(review_index_path),
        "human_finalization_report": str(finalization_report_path),
        "human_finalization_report_sha256": finalization_sha256,
        "total": EXPECTED_TOTAL,
        "training_eligible": eligible,
        "excluded": excluded,
        "unresolved_review": 0,
        "quality_counts": {"accepted": eligible, "excluded": excluded},
        "human_finalization_counts": {
            "completed": counts["completed"],
            "excluded": counts["excluded"],
        },
        "episodes": output_episodes,
        "human_review": {
            "protocol": HUMAN_PIPELINE,
            "report_sha256": finalization_sha256,
            "complete": True,
        },
    }
    data = _json_bytes(manifest)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(prefix=f".{output_path.name}.", dir=output_path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary_path, output_path)
    except FileExistsError as error:
        raise ManifestValidationError(f"Refusing to replace existing output: {output_path}") from error
    finally:
        temporary_path.unlink(missing_ok=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-manifest", type=Path, required=True)
    parser.add_argument("--human-finalization-report", type=Path, required=True)
    parser.add_argument("--review-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = build_human_progress_manifest(
        base_manifest_path=args.base_manifest,
        finalization_report_path=args.human_finalization_report,
        review_root=args.review_root,
        output_path=args.output,
    )
    print(json.dumps({key: manifest[key] for key in ("total", "training_eligible", "excluded")}, sort_keys=True))


if __name__ == "__main__":
    main()
