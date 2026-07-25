#!/usr/bin/env python3
"""Approve the complete 113-item VLM/agent-assisted release for object-progress training."""

from __future__ import annotations

import argparse
import copy
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any

import h5py

EXPECTED_TOTAL = 1_443
EXPECTED_BASE_ACCEPTED = 1_330
EXPECTED_APPROVAL_ITEMS = 113
APPROVAL_FORMAT = "phase_agent_assisted_annotation_approval_v1"
APPROVED_MANIFEST_FORMAT = "approved_progress_manifest_v2"
RELEASE_ID = "full_remaining_113_agent_assisted_v1"
ANNOTATION_CLASS = "vlm_agent_assisted"
SOURCE_FINALIZATION_FORMAT = "phase_manual_annotation_finalization_report_v1"
ALLOWED_PIPELINES = {
    "phase_annotation_v2.8_strict_retry_reannotation_v1",
    "phase_annotation_v2.7_agent_short_segment_repair_v1",
    "phase_annotation_v2.7_agent_retry_repair_v1",
}
EXPECTED_PROMPT = "provla_coarse_alignment_v1"
EXPECTED_VLM_MODEL = "doubao-seed-2-0-pro-260215"
UNCERTAINTY_NORMALIZATION = "segment_start_boundary_radius_v1"
_SHA256 = re.compile(r"[0-9a-f]{64}")
_EPISODE = re.compile(r"[^/]+/\d{4}")


class ApprovalValidationError(ValueError):
    """Raised when the owner-approved release cannot be authenticated."""


def _require(condition: bool, message: str) -> None:  # noqa: FBT001
    if not condition:
        raise ApprovalValidationError(message)


def _read_json(path: Path, label: str) -> dict[str, Any]:
    _require(path.is_file(), f"{label} does not exist: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    _require(isinstance(payload, dict), f"{label} must be a JSON object")
    return payload


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_bytes(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(_json_bytes(payload))
        handle.flush()
        os.fsync(handle.fileno())


def _episode_key(row: dict[str, Any], label: str) -> str:
    suite = row.get("suite")
    episode_id = row.get("episode_id")
    _require(isinstance(suite, str) and suite, f"{label} suite is invalid")
    _require(
        isinstance(episode_id, int) and not isinstance(episode_id, bool) and episode_id >= 0,
        f"{label} episode_id is invalid",
    )
    return f"{suite}/{episode_id:04d}"


def _resolve_path(reference: Path, value: Any, label: str) -> Path:
    _require(isinstance(value, str) and value, f"{label} path is invalid")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = reference.parent / path
    path = path.resolve()
    _require(path.is_file(), f"{label} does not exist: {path}")
    return path


def _validate_base_manifest(base: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], list[str]]:
    _require(
        {
            "total": base.get("total"),
            "training_eligible": base.get("training_eligible"),
            "excluded": base.get("excluded"),
            "unresolved_review": base.get("unresolved_review"),
        }
        == {
            "total": EXPECTED_TOTAL,
            "training_eligible": EXPECTED_BASE_ACCEPTED,
            "excluded": EXPECTED_APPROVAL_ITEMS,
            "unresolved_review": 0,
        },
        "Base manifest must be the trusted 1443/1330/113 release",
    )
    episodes = base.get("episodes")
    _require(isinstance(episodes, list) and len(episodes) == EXPECTED_TOTAL, "Base manifest has invalid episode count")
    by_key: dict[str, dict[str, Any]] = {}
    rejected: list[str] = []
    previous: tuple[str, int] | None = None
    for index, row in enumerate(episodes):
        _require(isinstance(row, dict), f"Base manifest row {index} is invalid")
        key = _episode_key(row, f"Base manifest row {index}")
        _require(key not in by_key, f"Base manifest has duplicate episode {key}")
        order = (row["suite"], row["episode_id"])
        _require(previous is None or previous < order, "Base manifest episode order is not canonical")
        previous = order
        eligible = row.get("training_eligible")
        _require(eligible in {True, False}, f"Base manifest eligibility is invalid for {key}")
        annotation_value = row.get("annotation")
        if eligible is True or annotation_value is not None:
            annotation = _resolve_path(Path("/"), annotation_value, f"Base manifest annotation {key}")
            if isinstance(row.get("annotation_sha256"), str):
                _require(
                    _SHA256.fullmatch(row["annotation_sha256"]) is not None
                    and _file_sha256(annotation) == row["annotation_sha256"],
                    f"Base manifest annotation hash mismatch for {key}",
                )
        by_key[key] = row
        if row["training_eligible"] is False:
            rejected.append(key)
    _require(len(rejected) == EXPECTED_APPROVAL_ITEMS, "Base manifest rejected count is not 113")
    return by_key, rejected


def _require_rfc3339(value: Any) -> str:
    _require(isinstance(value, str) and value.endswith("Z"), "approval.approved_at must be RFC3339 UTC")
    try:
        parsed = datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError as error:
        raise ApprovalValidationError("approval.approved_at must be RFC3339 UTC") from error
    _require(parsed.tzinfo is not None, "approval.approved_at must include UTC")
    return value


def _expected_uncertainty(annotation: dict[str, Any], episode: str) -> list[bool]:
    source = annotation.get("source")
    _require(isinstance(source, dict), f"Annotation source is invalid for {episode}")
    num_frames = source.get("num_frames")
    _require(
        isinstance(num_frames, int) and not isinstance(num_frames, bool) and num_frames > 0,
        f"Annotation frame count is invalid for {episode}",
    )
    segments = annotation.get("segments")
    _require(isinstance(segments, list) and segments, f"Annotation segments are invalid for {episode}")
    uncertainty = [False] * num_frames
    expected_start = 0
    for index, segment in enumerate(segments):
        _require(isinstance(segment, dict), f"Annotation segment is invalid for {episode}/{index}")
        _require(segment.get("segment_id") == index, f"Annotation segment order is invalid for {episode}/{index}")
        start = segment.get("start")
        end = segment.get("end")
        _require(isinstance(start, dict) and isinstance(end, dict), f"Annotation boundaries are invalid for {episode}/{index}")
        start_frame = start.get("frame")
        end_frame = end.get("frame")
        radius = start.get("uncertainty_radius")
        _require(
            isinstance(start_frame, int)
            and not isinstance(start_frame, bool)
            and isinstance(end_frame, int)
            and not isinstance(end_frame, bool)
            and start_frame == expected_start
            and start_frame < end_frame <= num_frames,
            f"Annotation coverage is invalid for {episode}/{index}",
        )
        _require(
            isinstance(radius, int) and not isinstance(radius, bool) and radius >= 0,
            f"Annotation uncertainty radius is invalid for {episode}/{index}",
        )
        if index:
            for frame in range(max(0, start_frame - radius), min(num_frames, start_frame + radius + 1)):
                uncertainty[frame] = True
        expected_start = end_frame
    _require(expected_start == num_frames, f"Annotation coverage does not close for {episode}")
    return uncertainty


def _validate_agent_annotation(
    annotation: dict[str, Any], *, episode: str, expected_row: dict[str, Any], require_normalized_mask: bool
) -> None:
    expected_keys = {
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
    _require(set(annotation) == expected_keys, f"Annotation schema is not exact for {episode}")
    _require(annotation.get("schema_version") == "2.2", f"Annotation schema version is invalid for {episode}")
    _require(annotation.get("episode_id") == expected_row.get("episode_id"), f"Annotation ID mismatch for {episode}")
    original_value = expected_row.get("annotation")
    if original_value is not None:
        original = _read_json(_resolve_path(Path("/"), original_value, episode), f"Base annotation {episode}")
        _require(
            {
                "episode_id": annotation.get("episode_id"),
                "task_name": annotation.get("task_name"),
                "source": annotation.get("source"),
            }
            == {
                "episode_id": original.get("episode_id"),
                "task_name": original.get("task_name"),
                "source": original.get("source"),
            },
            f"Annotation source identity differs from base for {episode}",
        )
    else:
        _require(
            expected_row.get("training_eligible") is False,
            f"Accepted base annotation is missing for {episode}",
        )
    source = annotation["source"]
    _require(
        isinstance(source, dict)
        and set(source) == {"hdf5_path", "demo_key", "fps", "num_frames"}
        and isinstance(source["hdf5_path"], str)
        and Path(source["hdf5_path"]).is_absolute()
        and isinstance(source["demo_key"], str)
        and re.fullmatch(r"demo_\d+", source["demo_key"]) is not None
        and isinstance(source["fps"], int | float)
        and not isinstance(source["fps"], bool)
        and float(source["fps"]) > 0,
        f"Annotation source schema is invalid for {episode}",
    )
    suite, _ = episode.split("/")
    _require(
        f"/{suite}/" in source["hdf5_path"].replace("\\", "/"),
        f"Annotation source suite identity is invalid for {episode}",
    )
    hdf5_path = Path(source["hdf5_path"]).resolve()
    _require(hdf5_path.is_file(), f"Annotation source HDF5 does not exist for {episode}: {hdf5_path}")
    _require(
        hdf5_path.stem == f"{annotation['task_name']}_demo",
        f"Annotation task name differs from HDF5 task path for {episode}",
    )
    with h5py.File(hdf5_path, "r") as hdf5_file:
        demo_path = f"data/{source['demo_key']}"
        _require(demo_path in hdf5_file, f"Annotation demo key does not exist in HDF5 for {episode}")
        demo = hdf5_file[demo_path]
        _require("actions" in demo and "obs" in demo, f"Annotation HDF5 demo schema is invalid for {episode}")
        _require(
            demo["actions"].shape[0] == source["num_frames"],
            f"Annotation action length differs from num_frames for {episode}",
        )
        observations = list(demo["obs"].values())
        _require(observations, f"Annotation HDF5 observations are empty for {episode}")
        _require(
            all(observation.shape[0] == source["num_frames"] for observation in observations),
            f"Annotation observation length differs from num_frames for {episode}",
        )
    plan = annotation["plan"]
    _require(isinstance(plan, list) and plan, f"Annotation plan is invalid for {episode}")
    plan_by_id: dict[str, dict[str, Any]] = {}
    for step in plan:
        _require(isinstance(step, dict), f"Annotation plan step is invalid for {episode}")
        primitive_id = step.get("primitive_id")
        _require(isinstance(primitive_id, str) and primitive_id and primitive_id not in plan_by_id, f"Annotation plan IDs are invalid for {episode}")
        _require(
            isinstance(step.get("primitive_type"), str)
            and isinstance(step.get("label"), str)
            and step.get("phase") in {"approach", "engage", "manipulate", "complete"}
            and isinstance(step.get("routing_roles"), list)
            and all(role in {"primary", "goal", "fixture", "gripper"} for role in step["routing_roles"])
            and isinstance(step.get("object_name"), str)
            and isinstance(step.get("destination_name"), str)
            and isinstance(step.get("skill_id"), int)
            and not isinstance(step.get("skill_id"), bool),
            f"Annotation plan step schema is invalid for {episode}/{primitive_id}",
        )
        plan_by_id[primitive_id] = step
    labels = annotation["frame_labels"]
    _require(
        isinstance(labels, dict)
        and set(labels) == {"primitive_ids", "phases", "routing_roles", "uncertainty_mask"},
        f"Annotation labels are invalid for {episode}",
    )
    num_frames = source["num_frames"]
    _require(
        all(isinstance(labels[name], list) and len(labels[name]) == num_frames for name in labels),
        f"Annotation label lengths are invalid for {episode}",
    )
    expected_primitive: list[str] = []
    expected_phase: list[str] = []
    expected_roles: list[list[str]] = []
    for segment in annotation["segments"]:
        primitive_id = segment.get("primitive_id")
        _require(primitive_id in plan_by_id, f"Annotation segment primitive is invalid for {episode}")
        step = plan_by_id[primitive_id]
        _require(
            segment.get("primitive_label") == step["label"]
            and segment.get("phase") == step["phase"]
            and segment.get("routing_roles") == step["routing_roles"],
            f"Annotation segment labels disagree with plan for {episode}",
        )
        duration = segment["end"]["frame"] - segment["start"]["frame"]
        expected_primitive.extend([primitive_id] * duration)
        expected_phase.extend([step["phase"]] * duration)
        expected_roles.extend([step["routing_roles"]] * duration)
    _require(
        labels["primitive_ids"] == expected_primitive
        and labels["phases"] == expected_phase
        and labels["routing_roles"] == expected_roles,
        f"Annotation labels disagree with segments for {episode}",
    )
    expected_uncertainty = _expected_uncertainty(annotation, episode)
    if require_normalized_mask:
        _require(
            labels["uncertainty_mask"] == expected_uncertainty,
            f"Annotation uncertainty mask is not normalized for {episode}",
        )
    quality = annotation["quality"]
    _require(
        isinstance(quality, dict)
        and set(quality) == {"status", "confidence", "reasons"}
        and quality.get("status") == "review"
        and isinstance(quality.get("confidence"), int | float)
        and not isinstance(quality.get("confidence"), bool)
        and 0 <= float(quality["confidence"]) <= 1
        and isinstance(quality.get("reasons"), list)
        and all(isinstance(reason, str) and reason for reason in quality["reasons"]),
        f"Annotation quality is invalid for {episode}",
    )
    provenance = annotation["provenance"]
    _require(
        isinstance(provenance, dict)
        and set(provenance) == {"pipeline_version", "prompt_version", "vlm_model", "request_cache_key"}
        and provenance.get("pipeline_version") in ALLOWED_PIPELINES
        and provenance.get("prompt_version") == EXPECTED_PROMPT
        and provenance.get("vlm_model") == EXPECTED_VLM_MODEL
        and provenance.get("vlm_model") != "none_human_only"
        and isinstance(provenance.get("request_cache_key"), str)
        and provenance["request_cache_key"],
        f"Annotation provenance is not approved VLM/agent-assisted provenance for {episode}",
    )


def _normalize_annotation(annotation: dict[str, Any], episode: str) -> dict[str, Any]:
    normalized = copy.deepcopy(annotation)
    normalized["frame_labels"]["uncertainty_mask"] = _expected_uncertainty(normalized, episode)
    return normalized


def _validate_source_report(
    report_path: Path, report: dict[str, Any], rejected: list[str], base_by_key: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    counts = report.get("counts")
    _require(
        report.get("format") == SOURCE_FINALIZATION_FORMAT
        and report.get("total") == EXPECTED_APPROVAL_ITEMS
        and report.get("complete") is True
        and counts == {"unstarted": 0, "draft": 0, "completed": EXPECTED_APPROVAL_ITEMS, "excluded": 0},
        "Source agent finalization report is not a complete 113-item release",
    )
    items = report.get("items")
    _require(isinstance(items, list) and len(items) == EXPECTED_APPROVAL_ITEMS, "Source report item count is invalid")
    expected_order = sorted(rejected)
    normalized_items: list[dict[str, Any]] = []
    for index, item in enumerate(items):
        _require(
            isinstance(item, dict) and set(item) == {"episode", "status", "output", "sha256"},
            f"Source report item {index} schema is invalid",
        )
        episode = item["episode"]
        _require(
            isinstance(episode, str)
            and _EPISODE.fullmatch(episode) is not None
            and episode == expected_order[index],
            "Source report identities are missing, duplicated, or reordered",
        )
        _require(item["status"] == "completed", f"Source report item is not completed for {episode}")
        output_path = _resolve_path(report_path, item["output"], f"Source report output {episode}")
        suite, episode_text = episode.split("/")
        _require(
            output_path.parent.name == suite and output_path.name == f"episode_{episode_text}.json",
            f"Source report output path identity mismatch for {episode}",
        )
        _require(
            isinstance(item["sha256"], str)
            and _SHA256.fullmatch(item["sha256"]) is not None
            and _file_sha256(output_path) == item["sha256"],
            f"Source report output hash mismatch for {episode}",
        )
        payload = _read_json(output_path, f"Source annotation {episode}")
        _validate_agent_annotation(
            payload,
            episode=episode,
            expected_row=base_by_key[episode],
            require_normalized_mask=False,
        )
        normalized_items.append({**item, "_output_path": output_path, "_payload": payload})
    return normalized_items


def build_owner_approved_progress_manifest(
    *,
    base_manifest_path: Path,
    source_finalization_report_path: Path,
    approved_at: str,
    output_root: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Materialize a full 1443-episode owner-approved release without altering source provenance."""

    base_manifest_path = base_manifest_path.expanduser().resolve()
    source_finalization_report_path = source_finalization_report_path.expanduser().resolve()
    output_root = output_root.expanduser().resolve()
    _require(not output_root.exists(), f"Refusing to replace output root: {output_root}")
    _require_rfc3339(approved_at)
    base = _read_json(base_manifest_path, "Base manifest")
    base_by_key, rejected = _validate_base_manifest(base)
    source_report = _read_json(source_finalization_report_path, "Source agent finalization report")
    source_items = _validate_source_report(source_finalization_report_path, source_report, rejected, base_by_key)
    source_by_key = {item["episode"]: item for item in source_items}
    _require(len(source_by_key) == EXPECTED_APPROVAL_ITEMS, "Source report has duplicate identities")

    output_root.parent.mkdir(parents=True, exist_ok=True)
    temporary_root = Path(tempfile.mkdtemp(prefix=f".{output_root.name}.building-", dir=output_root.parent))
    final_annotations_root = output_root / "annotations"
    temporary_annotations_root = temporary_root / "annotations"
    try:
        approval_items: list[dict[str, Any]] = []
        derived_by_key: dict[str, tuple[Path, str, dict[str, Any]]] = {}
        for episode in sorted(rejected):
            source_item = source_by_key[episode]
            suite, episode_text = episode.split("/")
            derived_path = temporary_annotations_root / suite / f"episode_{episode_text}.json"
            normalized = _normalize_annotation(source_item["_payload"], episode)
            _validate_agent_annotation(
                normalized,
                episode=episode,
                expected_row=base_by_key[episode],
                require_normalized_mask=True,
            )
            _write_json(derived_path, normalized)
            derived_hash = _file_sha256(derived_path)
            final_path = final_annotations_root / suite / f"episode_{episode_text}.json"
            derived_by_key[episode] = (final_path, derived_hash, normalized)
            approval_items.append(
                {
                    "episode": episode,
                    "decision": "approved",
                    "output": str(final_path),
                    "sha256": derived_hash,
                    "source_output": str(source_item["_output_path"]),
                    "source_sha256": source_item["sha256"],
                    "transformation": UNCERTAINTY_NORMALIZATION,
                }
            )

        approval_report = {
            "format": APPROVAL_FORMAT,
            "release_id": RELEASE_ID,
            "annotation_class": ANNOTATION_CLASS,
            "total": EXPECTED_APPROVAL_ITEMS,
            "complete": True,
            "human_review_claimed": False,
            "approval": {
                "status": "approved",
                "authority": "research_owner",
                "approved_by": "research_owner",
                "approved_at": approved_at,
                "purpose": "object_progress_training",
            },
            "source_finalization_report": str(source_finalization_report_path),
            "source_finalization_report_sha256": _file_sha256(source_finalization_report_path),
            "normalization": {
                "method": UNCERTAINTY_NORMALIZATION,
                "field": "frame_labels.uncertainty_mask",
                "source_provenance_preserved": True,
            },
            "items": approval_items,
        }
        approval_path = temporary_root / "annotation_approval_report.json"
        _write_json(approval_path, approval_report)
        approval_sha256 = _file_sha256(approval_path)

        output_episodes: list[dict[str, Any]] = []
        for key, base_row in sorted(base_by_key.items()):
            row = copy.deepcopy(base_row)
            if key in derived_by_key:
                final_path, derived_hash, normalized = derived_by_key[key]
                source_item = source_by_key[key]
                row.update(
                    {
                        "status": "accepted",
                        "training_eligible": True,
                        "final_status": "accepted",
                        "annotation": str(final_path),
                        "annotation_sha256": derived_hash,
                        "annotation_approval_decision": "approved",
                        "annotation_approval_output": str(final_path),
                        "annotation_approval_output_sha256": derived_hash,
                        "annotation_approval_source_output": str(source_item["_output_path"]),
                        "annotation_approval_source_output_sha256": source_item["sha256"],
                        "annotation_approval_transformation": UNCERTAINTY_NORMALIZATION,
                        "reasons": [*row.get("reasons", []), "research_owner_approval:vlm_agent_assisted"],
                        "provenance": copy.deepcopy(normalized["provenance"]),
                    }
                )
            else:
                annotation_path = _resolve_path(Path("/"), row.get("annotation"), f"Base annotation {key}")
                row["annotation_sha256"] = _file_sha256(annotation_path)
                _require(row.get("training_eligible") is True, f"Base accepted row lost eligibility for {key}")
                _require(row.get("final_status") == "accepted", f"Base accepted row is not final for {key}")
            output_episodes.append(row)

        manifest = {
            "format_version": APPROVED_MANIFEST_FORMAT,
            "release_id": RELEASE_ID,
            "created_at": approved_at,
            "scope": "full_remaining_1443_owner_approved_agent_assisted_v1",
            "pipeline_version": "phase_owner_approved_progress_manifest_v2",
            "source_base_manifest": str(base_manifest_path),
            "source_base_manifest_sha256": _file_sha256(base_manifest_path),
            "annotation_approval_report": str(output_root / approval_path.name),
            "annotation_approval_report_sha256": approval_sha256,
            "total": EXPECTED_TOTAL,
            "training_eligible": EXPECTED_TOTAL,
            "excluded": 0,
            "unresolved_review": 0,
            "quality_counts": {"accepted": EXPECTED_TOTAL, "excluded": 0},
            "annotation_release": {
                "class": ANNOTATION_CLASS,
                "authority": "research_owner",
                "report_sha256": approval_sha256,
                "complete": True,
                "human_review_claimed": False,
            },
            "episodes": output_episodes,
        }
        _write_json(temporary_root / "approved_progress_manifest.json", manifest)
        temporary_root.replace(output_root)
    except Exception:
        shutil.rmtree(temporary_root, ignore_errors=True)
        raise
    return approval_report, manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-manifest", type=Path, required=True)
    parser.add_argument("--source-finalization-report", type=Path, required=True)
    parser.add_argument("--approved-at", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    report, manifest = build_owner_approved_progress_manifest(
        base_manifest_path=args.base_manifest,
        source_finalization_report_path=args.source_finalization_report,
        approved_at=args.approved_at,
        output_root=args.output_root,
    )
    print(
        json.dumps(
            {
                "approval_report": report["format"],
                "training_eligible": manifest["training_eligible"],
                "excluded": manifest["excluded"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
