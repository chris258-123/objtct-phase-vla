"""Strict progress and role-address labels keyed by LIBERO+ sample identity."""

from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
import copy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import tempfile
from typing import Any

import h5py
import numpy as np

FORMAT_VERSION = "progress_sidecar_v3"
HUMAN_FINAL_MANIFEST_FORMAT = "human_final_progress_manifest_v1"
HUMAN_FINALIZATION_FORMAT = "phase_manual_annotation_finalization_report_v1"
APPROVED_MANIFEST_FORMAT = "approved_progress_manifest_v2"
OWNER_APPROVED_TRAINING_MANIFEST_FORMAT = "owner_approved_progress_training_manifest_v1"
ANNOTATION_APPROVAL_REPORT_FORMAT = "phase_agent_assisted_annotation_approval_v1"
ANNOTATION_RELEASE_ID = "full_remaining_113_agent_assisted_v1"
ANNOTATION_CLASS = "vlm_agent_assisted"
APPROVED_PIPELINES = {
    "phase_annotation_v2.8_strict_retry_reannotation_v1",
    "phase_annotation_v2.7_agent_short_segment_repair_v1",
    "phase_annotation_v2.7_agent_retry_repair_v1",
}
APPROVED_PROMPT = "provla_coarse_alignment_v1"
APPROVED_VLM_MODEL = "doubao-seed-2-0-pro-260215"
UNCERTAINTY_NORMALIZATION = "segment_start_boundary_radius_v1"
EXPECTED_TOTAL_EPISODES = 1443
EXPECTED_BASE_ELIGIBLE_EPISODES = 1330
EXPECTED_ELIGIBLE_EPISODES = 1443
EXPECTED_EXCLUDED_EPISODES = 113
ACTION_HORIZON = 10
MAX_SLOTS = 16
ROLE_NAMES = ("primary", "goal", "fixture")
PHASE_NAMES = ("approach", "engage", "manipulate", "complete")
PRIMITIVE_NAMES = (
    "move_to_source",
    "move_to_fixture",
    "close_gripper",
    "contact_object",
    "contact_fixture",
    "lift_object",
    "move_to_destination",
    "open_fixture",
    "close_fixture",
    "press_control",
    "rotate_control",
    "push_object",
    "tilt_object",
    "restore_object",
    "wipe_surface",
    "lower_object",
    "goal_reached",
)
PRIMITIVE_PHASE = {
    "move_to_source": "approach",
    "move_to_fixture": "approach",
    "close_gripper": "engage",
    "contact_object": "engage",
    "contact_fixture": "engage",
    "lift_object": "manipulate",
    "move_to_destination": "manipulate",
    "open_fixture": "manipulate",
    "close_fixture": "manipulate",
    "press_control": "manipulate",
    "rotate_control": "manipulate",
    "push_object": "manipulate",
    "tilt_object": "manipulate",
    "restore_object": "manipulate",
    "wipe_surface": "manipulate",
    "lower_object": "manipulate",
    "goal_reached": "complete",
}
TRANSITION_SEMANTICS = (
    "first frame whose current primitive, skill, role-validity, or role-object tuple differs from the preceding "
    "frame in the same episode"
)
COMPLETION_SEMANTICS = "current frame phase is complete"
ADDRESS_SEMANTICS = "positive persistent LIBERO+ metadata object ID; invalid roles use -1"
ARRAY_SPECS = {
    "episode_indices": ("episode_indices.int32.npy", np.dtype(np.int32), ()),
    "frame_indices": ("frame_indices.int32.npy", np.dtype(np.int32), ()),
    "primitive_ids": ("primitive_ids.uint8.npy", np.dtype(np.uint8), ()),
    "skill_ids": ("skill_ids.uint8.npy", np.dtype(np.uint8), ()),
    "phase_ids": ("phase_ids.uint8.npy", np.dtype(np.uint8), ()),
    "transition": ("transition.bool.npy", np.dtype(np.bool_), ()),
    "completion": ("completion.bool.npy", np.dtype(np.bool_), ()),
    "role_object_ids": ("role_object_ids.int32.npy", np.dtype(np.int32), (len(ROLE_NAMES),)),
    "role_valid": ("role_valid.bool.npy", np.dtype(np.bool_), (len(ROLE_NAMES),)),
    "uncertainty": ("uncertainty.bool.npy", np.dtype(np.bool_), ()),
}
_SHA256 = re.compile(r"[0-9a-f]{64}")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def schema_payload() -> dict[str, Any]:
    return {
        "format_version": FORMAT_VERSION,
        "action_horizon": ACTION_HORIZON,
        "roles": list(ROLE_NAMES),
        "phases": list(PHASE_NAMES),
        "primitives": list(PRIMITIVE_NAMES),
        "transition_semantics": TRANSITION_SEMANTICS,
        "completion_semantics": COMPLETION_SEMANTICS,
        "address_semantics": ADDRESS_SEMANTICS,
        "arrays": {
            name: {"filename": filename, "dtype": dtype.name, "tail_shape": list(tail_shape)}
            for name, (filename, dtype, tail_shape) in ARRAY_SPECS.items()
        },
    }


def schema_sha256() -> str:
    return _json_sha256(schema_payload())


def _normalize_instance(value: str) -> str:
    normalized = value.lower().replace("_", " ").replace("-", " ")
    return re.sub(r"\s+", " ", normalized).strip()


def _normalize_base(value: str) -> str:
    return re.sub(r"\s+\d+$", "", _normalize_instance(value))


def load_role_aliases(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("format_version") != "progress_role_aliases_v1":
        raise ValueError(f"Unsupported progress role alias version: {payload.get('format_version')!r}")
    if set(payload) != {"format_version", "tasks"} or not isinstance(payload["tasks"], dict):
        raise ValueError("Progress role aliases must contain only format_version and tasks")
    for task, role_map in payload["tasks"].items():
        if not task or not isinstance(role_map, dict) or not role_map:
            raise ValueError(f"Invalid task-scoped alias block for {task!r}")
        unknown_roles = set(role_map) - set(ROLE_NAMES)
        if unknown_roles:
            raise ValueError(f"Unknown alias roles for {task}: {sorted(unknown_roles)}")
        for role, source_map in role_map.items():
            if not isinstance(source_map, dict) or not source_map:
                raise ValueError(f"Empty alias map for {task}/{role}")
            for source, rule in source_map.items():
                if not source or set(rule) != {"candidate", "selector"}:
                    raise ValueError(f"Malformed alias rule for {task}/{role}/{source}")
                if not isinstance(rule["candidate"], str) or not rule["candidate"]:
                    raise ValueError(f"Alias candidate is empty for {task}/{role}/{source}")
                if rule["selector"] not in {"unique", "leftmost", "rightmost"}:
                    raise ValueError(f"Invalid alias selector for {task}/{role}/{source}: {rule['selector']!r}")
    return payload


def declared_alias_keys(aliases: dict[str, Any]) -> set[tuple[str, str, str]]:
    return {
        (task, role, source)
        for task, role_map in aliases["tasks"].items()
        for role, source_map in role_map.items()
        for source in source_map
    }


def resolve_role_address(
    *,
    task: str,
    role: str,
    source: str,
    candidates: list[str],
    task_nouns: list[str],
    initial_boxes: dict[str, Any],
    aliases: dict[str, Any],
    used_aliases: set[tuple[str, str, str]],
) -> tuple[int, str, str]:
    if role not in ROLE_NAMES:
        raise ValueError(f"Unknown progress role: {role!r}")
    task_instances = {_normalize_instance(noun) for noun in task_nouns}
    relevant = [candidate for candidate in candidates if _normalize_instance(candidate) in task_instances]
    if not relevant:
        raise ValueError(f"Task nouns select no candidate addresses for {task}: {task_nouns}")

    key = (task, role, source)
    rule = aliases["tasks"].get(task, {}).get(role, {}).get(source)
    if rule is None:
        candidate_query = source
        selector = "unique"
    else:
        used_aliases.add(key)
        candidate_query = rule["candidate"]
        selector = rule["selector"]

    query_base = _normalize_base(candidate_query)
    matches = [candidate for candidate in relevant if _normalize_base(candidate) == query_base]
    if not matches:
        raise ValueError(
            f"No exact address mapping for {task}/{role}/{source!r}; query={candidate_query!r}, relevant={relevant}"
        )
    if selector == "unique":
        if len(matches) != 1:
            raise ValueError(f"Ambiguous exact address mapping for {task}/{role}/{source!r}: {matches}")
        resolved = matches[0]
    else:
        if len(matches) < 2:
            raise ValueError(f"Selector {selector} requires multiple addresses for {task}/{role}/{source!r}")
        centers = {candidate: float(initial_boxes[candidate][1][0]) for candidate in matches}
        if len(set(centers.values())) != len(centers):
            raise ValueError(f"Selector {selector} has tied initial x coordinates: {centers}")
        ordered = sorted(matches, key=centers.__getitem__)
        resolved = ordered[0] if selector == "leftmost" else ordered[-1]
    return int(initial_boxes[resolved][0]), resolved, selector


def progress_transition_mask(
    episode_indices: np.ndarray,
    primitive_ids: np.ndarray,
    skill_ids: np.ndarray,
    role_object_ids: np.ndarray,
    role_valid: np.ndarray,
) -> np.ndarray:
    transition = np.zeros(len(episode_indices), dtype=np.bool_)
    transition[1:] = (episode_indices[1:] == episode_indices[:-1]) & (
        (primitive_ids[1:] != primitive_ids[:-1])
        | (skill_ids[1:] != skill_ids[:-1])
        | np.any(role_object_ids[1:] != role_object_ids[:-1], axis=1)
        | np.any(role_valid[1:] != role_valid[:-1], axis=1)
    )
    return transition


class ProgressSidecar:
    """Read-only, mmap-backed progress supervision with a self-auditing schema."""

    def __init__(self, directory: str | Path):
        self.directory = Path(directory).expanduser().resolve()
        self.report = json.loads((self.directory / "report.json").read_text(encoding="utf-8"))
        if self.report.get("status") != "PASS":
            raise ValueError(f"Progress sidecar is not released: {self.report.get('status')!r}")
        if self.report.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"Unsupported progress sidecar version: {self.report.get('format_version')!r}")
        if self.report.get("schema_sha256") != schema_sha256():
            raise ValueError("Progress sidecar schema hash mismatch")
        eligible_episodes = self.report.get("eligible_episodes")
        if (
            not isinstance(eligible_episodes, int)
            or isinstance(eligible_episodes, bool)
            or eligible_episodes <= 0
            or eligible_episodes > EXPECTED_TOTAL_EPISODES
        ):
            raise ValueError("Progress sidecar eligible episode count is invalid")
        self.eligible_episodes = eligible_episodes
        approval_report_sha256 = self.report.get("annotation_approval_report_sha256")
        if not isinstance(approval_report_sha256, str) or _SHA256.fullmatch(approval_report_sha256) is None:
            raise ValueError("Progress sidecar annotation approval report SHA256 is invalid")
        if self.report.get("action_horizon") != ACTION_HORIZON:
            raise ValueError("Progress sidecar action horizon mismatch")

        sample_path = self.directory / "sample_ids.txt"
        self.sample_ids = tuple(sample_path.read_text(encoding="utf-8").splitlines())
        rows = len(self.sample_ids)
        if rows != self.report.get("rows"):
            raise ValueError("Progress sidecar row count differs from report")
        if len(set(self.sample_ids)) != rows:
            raise ValueError("Progress sidecar sample IDs are not unique")
        if self.report["files"]["sample_ids.txt"]["sha256"] != file_sha256(sample_path):
            raise ValueError("Progress sidecar sample ID hash mismatch")

        self._arrays = {
            name: np.load(self.directory / filename, mmap_mode="r") for name, (filename, _, _) in ARRAY_SPECS.items()
        }
        for name, (filename, dtype, tail_shape) in ARRAY_SPECS.items():
            array = self._arrays[name]
            expected_shape = (rows, *tail_shape)
            if array.shape != expected_shape or array.dtype != dtype:
                raise ValueError(
                    f"Progress sidecar {name} contract mismatch: "
                    f"shape={array.shape}, dtype={array.dtype}, expected={expected_shape}/{dtype}"
                )
            file_record = self.report["files"][filename]
            if file_record != {
                "dtype": dtype.name,
                "sha256": file_sha256(self.directory / filename),
                "shape": list(expected_shape),
            }:
                raise ValueError(f"Progress sidecar file record mismatch for {filename}")
        self._validate_semantics()
        self.row_by_sample_id = {sample_id: row for row, sample_id in enumerate(self.sample_ids)}

    def _validate_semantics(self) -> None:
        episode = self._arrays["episode_indices"]
        frame = self._arrays["frame_indices"]
        primitive = self._arrays["primitive_ids"]
        skill = self._arrays["skill_ids"]
        phase = self._arrays["phase_ids"]
        transition = self._arrays["transition"]
        completion = self._arrays["completion"]
        role_object_ids = self._arrays["role_object_ids"]
        role_valid = self._arrays["role_valid"]

        unique_episode, first_rows, counts = np.unique(episode, return_index=True, return_counts=True)
        if not np.array_equal(unique_episode, np.arange(self.eligible_episodes, dtype=np.int32)):
            raise ValueError("Progress sidecar episode indices must be contiguous and cover every eligible episode")
        if not np.array_equal(first_rows, np.cumsum(np.r_[0, counts[:-1]])):
            raise ValueError("Progress sidecar episode rows must be contiguous")
        for start, count in zip(first_rows, counts, strict=True):
            if not np.array_equal(frame[start : start + count], np.arange(count, dtype=np.int32)):
                raise ValueError(f"Progress sidecar frame indices are not contiguous at row {start}")
        sample_frames = np.asarray([int(sample_id.rsplit("/", 1)[1]) for sample_id in self.sample_ids])
        if not np.array_equal(sample_frames, frame):
            raise ValueError("Progress sidecar sample IDs disagree with frame indices")
        sample_episode_keys = np.asarray([sample_id.rsplit("/", 1)[0] for sample_id in self.sample_ids])
        episode_keys = []
        for start, count in zip(first_rows, counts, strict=True):
            keys = np.unique(sample_episode_keys[start : start + count])
            if len(keys) != 1:
                raise ValueError(f"Progress sidecar sample identity changes within episode at row {start}")
            episode_keys.append(str(keys[0]))
        if len(set(episode_keys)) != self.eligible_episodes:
            raise ValueError("Progress sidecar episode sample identities are not unique")
        if np.any(primitive >= len(PRIMITIVE_NAMES)) or np.any(skill >= 2) or np.any(phase >= len(PHASE_NAMES)):
            raise ValueError("Progress sidecar categorical label is outside its vocabulary")
        primitive_phase_ids = np.asarray(
            [PHASE_NAMES.index(PRIMITIVE_PHASE[name]) for name in PRIMITIVE_NAMES], dtype=np.uint8
        )
        if not np.array_equal(phase, primitive_phase_ids[primitive]):
            raise ValueError("Progress phase labels do not match the primitive taxonomy")

        expected_transition = progress_transition_mask(episode, primitive, skill, role_object_ids, role_valid)
        if not np.array_equal(transition, expected_transition):
            raise ValueError("Progress transition labels do not match within-episode progress tuple changes")
        if not np.array_equal(completion, phase == PHASE_NAMES.index("complete")):
            raise ValueError("Progress completion labels do not match complete phase")
        if np.any(role_object_ids[~role_valid] != -1):
            raise ValueError("Invalid progress roles must use object ID -1")
        if np.any(role_object_ids[role_valid] <= 0):
            raise ValueError("Valid progress role object IDs must be positive persistent metadata IDs")

    def has(self, sample_id: str) -> bool:
        return sample_id in self.row_by_sample_id

    def array(self, name: str) -> np.ndarray:
        return self._arrays[name]

    def lookup(self, sample_id: str) -> dict[str, np.ndarray]:
        try:
            row = self.row_by_sample_id[sample_id]
        except KeyError as error:
            raise KeyError(f"LIBERO+ sample has no progress sidecar row: {sample_id}") from error
        return {f"progress_{name}": np.asarray(array[row]) for name, array in self._arrays.items()}


def _resolve_report_output(report_path: Path, output: Any, episode: str) -> Path:
    if not isinstance(output, str) or not output:
        raise ValueError(f"Human finalization item {episode} has no output")
    output_path = Path(output).expanduser()
    if not output_path.is_absolute():
        output_path = report_path.parent / output_path
    output_path = output_path.resolve()
    if not output_path.is_file():
        raise ValueError(f"Human finalization output does not exist for {episode}: {output_path}")
    return output_path


def _resolve_authenticated_json(
    manifest_path: Path, manifest: dict[str, Any], *, path_field: str, sha256_field: str
) -> tuple[Path, dict[str, Any]]:
    value = manifest.get(path_field)
    expected_sha256 = manifest.get(sha256_field)
    if (
        not isinstance(value, str)
        or not value
        or not isinstance(expected_sha256, str)
        or _SHA256.fullmatch(expected_sha256) is None
    ):
        raise ValueError(f"Human-final manifest {path_field} authentication is invalid")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = manifest_path.parent / path
    path = path.resolve()
    if not path.is_file() or file_sha256(path) != expected_sha256:
        raise ValueError(f"Human-final manifest {path_field} SHA256 mismatch")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Human-final manifest {path_field} must be a JSON object")
    return path, payload


def load_human_final_manifest(
    manifest_path: str | Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Authenticate the human-final manifest and return its eligible episodes."""

    manifest_path = Path(manifest_path).expanduser().resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("format_version") != HUMAN_FINAL_MANIFEST_FORMAT:
        raise ValueError(f"Progress builds require {HUMAN_FINAL_MANIFEST_FORMAT!r}")
    total = manifest.get("total")
    eligible_count = manifest.get("training_eligible")
    excluded_count = manifest.get("excluded")
    if (
        total != EXPECTED_TOTAL_EPISODES
        or not isinstance(eligible_count, int)
        or isinstance(eligible_count, bool)
        or not isinstance(excluded_count, int)
        or isinstance(excluded_count, bool)
        or eligible_count < EXPECTED_BASE_ELIGIBLE_EPISODES
        or eligible_count > EXPECTED_TOTAL_EPISODES
        or excluded_count < 0
        or eligible_count + excluded_count != EXPECTED_TOTAL_EPISODES
        or manifest.get("unresolved_review") != 0
    ):
        raise ValueError("Human-final manifest summary is invalid")

    base_path, base_manifest = _resolve_authenticated_json(
        manifest_path,
        manifest,
        path_field="source_base_manifest",
        sha256_field="source_base_manifest_sha256",
    )
    del base_path
    review_index_path, review_index = _resolve_authenticated_json(
        manifest_path,
        manifest,
        path_field="trusted_review_index",
        sha256_field="trusted_review_index_sha256",
    )
    del review_index_path
    report_path, report = _resolve_authenticated_json(
        manifest_path,
        manifest,
        path_field="human_finalization_report",
        sha256_field="human_finalization_report_sha256",
    )
    counts = report.get("counts") if isinstance(report, dict) else None
    if (
        not isinstance(report, dict)
        or report.get("format") != HUMAN_FINALIZATION_FORMAT
        or report.get("total") != EXPECTED_EXCLUDED_EPISODES
        or report.get("complete") is not True
        or not isinstance(counts, dict)
        or set(counts) != {"unstarted", "draft", "completed", "excluded"}
        or counts.get("unstarted") != 0
        or counts.get("draft") != 0
        or not isinstance(counts.get("completed"), int)
        or isinstance(counts.get("completed"), bool)
        or not isinstance(counts.get("excluded"), int)
        or isinstance(counts.get("excluded"), bool)
        or counts["completed"] < 0
        or counts["excluded"] < 0
        or counts["completed"] + counts["excluded"] != EXPECTED_EXCLUDED_EPISODES
    ):
        raise ValueError("Human finalization report is incomplete or inconsistent")

    episodes = manifest.get("episodes")
    if not isinstance(episodes, list) or len(episodes) != EXPECTED_TOTAL_EPISODES:
        raise ValueError("Human-final manifest must contain exactly 1443 episode records")
    indexed: dict[str, dict[str, Any]] = {}
    for index, episode in enumerate(episodes):
        if not isinstance(episode, dict):
            raise ValueError(f"Human-final manifest episode {index} is not an object")
        suite = episode.get("suite")
        episode_id = episode.get("episode_id")
        if (
            not isinstance(suite, str)
            or not suite
            or not isinstance(episode_id, int)
            or isinstance(episode_id, bool)
            or episode_id < 0
        ):
            raise ValueError(f"Human-final manifest episode {index} has an invalid identity")
        key = f"{suite}/{episode_id:04d}"
        if key in indexed:
            raise ValueError(f"Human-final manifest contains duplicate episode {key}")
        indexed[key] = episode

    items = report.get("items")
    if not isinstance(items, list) or len(items) != EXPECTED_EXCLUDED_EPISODES:
        raise ValueError("Human finalization report must contain exactly 113 items")
    observed = Counter()
    report_episodes: set[str] = set()
    base_episodes = base_manifest.get("episodes")
    if (
        base_manifest.get("total") != EXPECTED_TOTAL_EPISODES
        or base_manifest.get("training_eligible") != EXPECTED_BASE_ELIGIBLE_EPISODES
        or base_manifest.get("excluded") != EXPECTED_EXCLUDED_EPISODES
        or not isinstance(base_episodes, list)
        or len(base_episodes) != EXPECTED_TOTAL_EPISODES
    ):
        raise ValueError("Human-final manifest is not bound to the trusted 1443/1330/113 base")
    base_rejected = {
        f"{item['suite']}/{int(item['episode_id']):04d}"
        for item in base_episodes
        if isinstance(item, dict) and item.get("training_eligible") is False
    }
    review_cases = review_index.get("cases")
    review_episodes = (
        {case.get("episode") for case in review_cases if isinstance(case, dict)}
        if isinstance(review_cases, list)
        else set()
    )
    if (
        len(base_rejected) != EXPECTED_EXCLUDED_EPISODES
        or review_index.get("expected") != EXPECTED_EXCLUDED_EPISODES
        or review_index.get("ready") != EXPECTED_EXCLUDED_EPISODES
        or not isinstance(review_cases, list)
        or len(review_cases) != EXPECTED_EXCLUDED_EPISODES
        or review_episodes != base_rejected
    ):
        raise ValueError("Trusted base and review-index rejected episode identities disagree")
    for index, item in enumerate(items):
        if not isinstance(item, dict) or set(item) != {"episode", "status", "output", "sha256"}:
            raise ValueError(f"Human finalization item {index} violates the exact schema")
        episode = item["episode"]
        status = item["status"]
        if (
            not isinstance(episode, str)
            or re.fullmatch(r"[^/]+/\d{4}", episode) is None
            or episode in report_episodes
            or episode not in indexed
            or status not in {"completed", "excluded"}
        ):
            raise ValueError(f"Human finalization item {index} has invalid identity or status")
        expected_sha256 = item["sha256"]
        output_path = _resolve_report_output(report_path, item["output"], episode)
        if (
            not isinstance(expected_sha256, str)
            or _SHA256.fullmatch(expected_sha256) is None
            or file_sha256(output_path) != expected_sha256
        ):
            raise ValueError(f"Human finalization output SHA256 mismatch for {episode}")
        row = indexed[episode]
        if (
            row.get("human_finalization_status") != status
            or row.get("human_finalization_output") != str(output_path)
            or row.get("human_finalization_output_sha256") != expected_sha256
        ):
            raise ValueError(f"Human-final manifest row does not match finalization item {episode}")
        output_payload = json.loads(output_path.read_text(encoding="utf-8"))
        if status == "completed":
            if (
                row.get("training_eligible") is not True
                or row.get("final_status") != "accepted"
                or row.get("annotation") != str(output_path)
                or row.get("annotation_sha256") != expected_sha256
                or output_payload.get("schema_version") != "2.2"
                or output_payload.get("provenance", {}).get("pipeline_version") != "phase_manual_annotation_113_v1"
                or output_payload.get("provenance", {}).get("vlm_model") != "none_human_only"
            ):
                raise ValueError(f"Completed human annotation is not an accepted human-only row: {episode}")
        elif (
            row.get("training_eligible") is not False
            or row.get("final_status") != "excluded"
            or not isinstance(row.get("exclusion_reason"), str)
            or not row["exclusion_reason"]
            or output_payload.get("format") != "phase_manual_exclusion_v1"
            or output_payload.get("episode") != episode
            or output_payload.get("reason") != row["exclusion_reason"]
        ):
            raise ValueError(f"Human exclusion is not an explicit ineligible row: {episode}")
        report_episodes.add(episode)
        observed[status] += 1
    if observed != Counter({"completed": counts["completed"], "excluded": counts["excluded"]}):
        raise ValueError("Human finalization item statuses disagree with report counts")
    if report_episodes != base_rejected:
        raise ValueError("Human finalization identity set differs from the trusted rejected base set")
    if eligible_count != EXPECTED_BASE_ELIGIBLE_EPISODES + counts["completed"] or excluded_count != counts["excluded"]:
        raise ValueError("Human-final manifest dynamic counts disagree with finalization report")

    eligible = [episode for episode in episodes if episode.get("training_eligible") is True]
    if len(eligible) != eligible_count:
        raise ValueError("Human-final manifest eligible rows disagree with its summary")
    for episode in eligible:
        annotation_path = Path(episode.get("annotation", "")).expanduser().resolve()
        annotation_sha256 = episode.get("annotation_sha256")
        if (
            episode.get("final_status") != "accepted"
            or not annotation_path.is_file()
            or not isinstance(annotation_sha256, str)
            or _SHA256.fullmatch(annotation_sha256) is None
            or file_sha256(annotation_path) != annotation_sha256
        ):
            raise ValueError(f"Eligible human-final row has invalid annotation authentication: {episode}")
    return manifest, sorted(eligible, key=lambda episode: (episode["suite"], int(episode["episode_id"])))


def _require_rfc3339_utc(value: Any, label: str) -> None:
    if not isinstance(value, str) or not value.endswith("Z"):
        raise ValueError(f"{label} must be RFC3339 UTC")
    try:
        parsed = datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError as error:
        raise ValueError(f"{label} must be RFC3339 UTC") from error
    if parsed.tzinfo is None:
        raise ValueError(f"{label} must include UTC")


def _resolve_approval_output(report_path: Path, value: Any, episode: str, field: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"Annotation approval item {episode} has no {field}")
    output_path = Path(value).expanduser()
    if not output_path.is_absolute():
        output_path = report_path.parent / output_path
    output_path = output_path.resolve()
    if not output_path.is_file():
        raise ValueError(f"Annotation approval item {episode} {field} does not exist: {output_path}")
    return output_path


def validate_annotation_approval_report(path: str | Path) -> str:
    """Authenticate the explicit research-owner VLM/agent-assisted approval release."""

    report_path = Path(path).expanduser().resolve()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    expected_fields = {
        "format",
        "release_id",
        "annotation_class",
        "total",
        "complete",
        "approval",
        "source_finalization_report",
        "source_finalization_report_sha256",
        "normalization",
        "human_review_claimed",
        "items",
    }
    if not isinstance(report, dict) or set(report) != expected_fields:
        raise ValueError("Annotation approval report schema is invalid")
    if (
        report["format"] != ANNOTATION_APPROVAL_REPORT_FORMAT
        or report["release_id"] != ANNOTATION_RELEASE_ID
        or report["annotation_class"] != ANNOTATION_CLASS
        or report["total"] != EXPECTED_EXCLUDED_EPISODES
        or report["complete"] is not True
        or report["human_review_claimed"] is not False
    ):
        raise ValueError("Annotation approval report release identity is invalid")
    approval = report["approval"]
    if (
        not isinstance(approval, dict)
        or approval
        != {
            "status": "approved",
            "authority": "research_owner",
            "approved_by": "research_owner",
            "approved_at": approval.get("approved_at"),
            "purpose": "object_progress_training",
        }
    ):
        raise ValueError("Annotation approval authority is invalid")
    _require_rfc3339_utc(approval["approved_at"], "Annotation approval timestamp")
    normalization = report["normalization"]
    if normalization != {
        "method": UNCERTAINTY_NORMALIZATION,
        "field": "frame_labels.uncertainty_mask",
        "source_provenance_preserved": True,
    }:
        raise ValueError("Annotation approval normalization contract is invalid")
    source_report_path = _resolve_approval_output(
        report_path, report["source_finalization_report"], "source_report", "source finalization report"
    )
    source_report_sha256 = report["source_finalization_report_sha256"]
    if not isinstance(source_report_sha256, str) or _SHA256.fullmatch(source_report_sha256) is None:
        raise ValueError("Annotation approval source finalization SHA256 is invalid")
    if file_sha256(source_report_path) != source_report_sha256:
        raise ValueError("Annotation approval source finalization SHA256 mismatch")
    source_report = json.loads(source_report_path.read_text(encoding="utf-8"))
    if (
        not isinstance(source_report, dict)
        or source_report.get("format") != HUMAN_FINALIZATION_FORMAT
        or source_report.get("total") != EXPECTED_EXCLUDED_EPISODES
        or source_report.get("complete") is not True
    ):
        raise ValueError("Annotation approval source finalization report is invalid")
    source_items = source_report.get("items")
    if not isinstance(source_items, list) or len(source_items) != EXPECTED_EXCLUDED_EPISODES:
        raise ValueError("Annotation approval source finalization item count is invalid")
    source_by_episode: dict[str, dict[str, Any]] = {}
    for source_item in source_items:
        if (
            not isinstance(source_item, dict)
            or set(source_item) != {"episode", "status", "output", "sha256"}
            or not isinstance(source_item.get("episode"), str)
            or source_item["episode"] in source_by_episode
            or source_item.get("status") != "completed"
            or not isinstance(source_item.get("sha256"), str)
            or _SHA256.fullmatch(source_item["sha256"]) is None
        ):
            raise ValueError("Annotation approval source finalization items are invalid")
        source_by_episode[source_item["episode"]] = source_item
    items = report["items"]
    if not isinstance(items, list) or len(items) != EXPECTED_EXCLUDED_EPISODES:
        raise ValueError("Annotation approval report must contain exactly 113 items")
    previous_episode: str | None = None
    seen: set[str] = set()
    for index, item in enumerate(items):
        expected_item_fields = {
            "episode",
            "decision",
            "output",
            "sha256",
            "source_output",
            "source_sha256",
            "transformation",
        }
        if not isinstance(item, dict) or set(item) != expected_item_fields:
            raise ValueError(f"Annotation approval item {index} schema is invalid")
        episode = item["episode"]
        if (
            not isinstance(episode, str)
            or re.fullmatch(r"[^/]+/\d{4}", episode) is None
            or episode in seen
            or (previous_episode is not None and previous_episode >= episode)
            or item["decision"] != "approved"
            or item["transformation"] != UNCERTAINTY_NORMALIZATION
        ):
            raise ValueError("Annotation approval identities are missing, duplicated, or reordered")
        output_path = _resolve_approval_output(report_path, item["output"], episode, "output")
        source_output_path = _resolve_approval_output(report_path, item["source_output"], episode, "source output")
        output_sha256 = item["sha256"]
        source_sha256 = item["source_sha256"]
        if (
            not isinstance(output_sha256, str)
            or _SHA256.fullmatch(output_sha256) is None
            or file_sha256(output_path) != output_sha256
            or not isinstance(source_sha256, str)
            or _SHA256.fullmatch(source_sha256) is None
            or file_sha256(source_output_path) != source_sha256
        ):
            raise ValueError(f"Annotation approval output SHA256 mismatch for {episode}")
        source_item = source_by_episode.get(episode)
        if (
            source_item is None
            or str(source_output_path) != str(_resolve_approval_output(
                source_report_path, source_item["output"], episode, "source output"
            ))
            or source_sha256 != source_item["sha256"]
        ):
            raise ValueError(f"Annotation approval source output is not bound to source report for {episode}")
        output_payload = json.loads(output_path.read_text(encoding="utf-8"))
        source_payload = json.loads(source_output_path.read_text(encoding="utf-8"))
        provenance = output_payload.get("provenance") if isinstance(output_payload, dict) else None
        if (
            not isinstance(provenance, dict)
            or provenance.get("pipeline_version") not in APPROVED_PIPELINES
            or provenance.get("prompt_version") != APPROVED_PROMPT
            or provenance.get("vlm_model") != APPROVED_VLM_MODEL
            or provenance.get("vlm_model") == "none_human_only"
        ):
            raise ValueError(f"Annotation approval provenance is not VLM/agent-assisted for {episode}")
        if not isinstance(source_payload, dict) or source_payload.get("provenance") != provenance:
            raise ValueError(f"Annotation approval provenance was not preserved for {episode}")
        source_without_mask = copy.deepcopy(source_payload)
        output_without_mask = copy.deepcopy(output_payload)
        try:
            del source_without_mask["frame_labels"]["uncertainty_mask"]
            del output_without_mask["frame_labels"]["uncertainty_mask"]
        except (KeyError, TypeError) as error:
            raise ValueError(f"Annotation approval uncertainty mask is missing for {episode}") from error
        if source_without_mask != output_without_mask:
            raise ValueError(f"Annotation approval changed fields other than uncertainty_mask for {episode}")
        seen.add(episode)
        previous_episode = episode
    return file_sha256(report_path)


def load_approved_progress_manifest(manifest_path: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Authenticate the explicit 1443-episode owner-approved training manifest."""

    manifest_path = Path(manifest_path).expanduser().resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("format_version") != APPROVED_MANIFEST_FORMAT:
        raise ValueError(f"Progress builds require {APPROVED_MANIFEST_FORMAT!r}")
    if (
        manifest.get("release_id") != ANNOTATION_RELEASE_ID
        or manifest.get("total") != EXPECTED_TOTAL_EPISODES
        or manifest.get("training_eligible") != EXPECTED_ELIGIBLE_EPISODES
        or manifest.get("excluded") != 0
        or manifest.get("unresolved_review") != 0
    ):
        raise ValueError("Approved progress manifest summary is invalid")
    annotation_release = manifest.get("annotation_release")
    if (
        not isinstance(annotation_release, dict)
        or annotation_release
        != {
            "class": ANNOTATION_CLASS,
            "authority": "research_owner",
            "report_sha256": annotation_release.get("report_sha256"),
            "complete": True,
            "human_review_claimed": False,
        }
        or not isinstance(annotation_release["report_sha256"], str)
        or _SHA256.fullmatch(annotation_release["report_sha256"]) is None
    ):
        raise ValueError("Approved progress manifest release identity is invalid")
    base_path, base_manifest = _resolve_authenticated_json(
        manifest_path,
        manifest,
        path_field="source_base_manifest",
        sha256_field="source_base_manifest_sha256",
    )
    del base_path
    approval_path, approval_report = _resolve_authenticated_json(
        manifest_path,
        manifest,
        path_field="annotation_approval_report",
        sha256_field="annotation_approval_report_sha256",
    )
    approval_sha256 = validate_annotation_approval_report(approval_path)
    if (
        approval_report.get("release_id") != ANNOTATION_RELEASE_ID
        or approval_sha256 != annotation_release["report_sha256"]
        or approval_sha256 != manifest["annotation_approval_report_sha256"]
    ):
        raise ValueError("Approved progress manifest is not bound to its approval report")
    base_episodes = base_manifest.get("episodes")
    if (
        base_manifest.get("total") != EXPECTED_TOTAL_EPISODES
        or base_manifest.get("training_eligible") != EXPECTED_BASE_ELIGIBLE_EPISODES
        or base_manifest.get("excluded") != EXPECTED_EXCLUDED_EPISODES
        or base_manifest.get("unresolved_review") != 0
        or not isinstance(base_episodes, list)
        or len(base_episodes) != EXPECTED_TOTAL_EPISODES
    ):
        raise ValueError("Approved progress manifest is not bound to the trusted 1443/1330/113 base")
    base_by_key: dict[str, dict[str, Any]] = {}
    base_rejected: list[str] = []
    previous_base: tuple[str, int] | None = None
    for index, row in enumerate(base_episodes):
        if not isinstance(row, dict):
            raise ValueError(f"Base manifest row {index} is invalid")
        suite = row.get("suite")
        episode_id = row.get("episode_id")
        if (
            not isinstance(suite, str)
            or not suite
            or not isinstance(episode_id, int)
            or isinstance(episode_id, bool)
            or episode_id < 0
        ):
            raise ValueError(f"Base manifest row {index} identity is invalid")
        order = (suite, episode_id)
        if previous_base is not None and previous_base >= order:
            raise ValueError("Base manifest episode order is not canonical")
        previous_base = order
        key = f"{suite}/{episode_id:04d}"
        base_by_key[key] = row
        if row.get("training_eligible") is False:
            base_rejected.append(key)
    if len(base_by_key) != EXPECTED_TOTAL_EPISODES or len(base_rejected) != EXPECTED_EXCLUDED_EPISODES:
        raise ValueError("Base manifest episode identity contract is invalid")
    approval_items = approval_report["items"]
    approval_by_key = {item["episode"]: item for item in approval_items}
    if list(approval_by_key) != base_rejected:
        raise ValueError("Approval report identities differ from the rejected base set")
    items = manifest.get("items")
    if not isinstance(items, list) or len(items) != EXPECTED_TOTAL_EPISODES:
        raise ValueError("Approved progress manifest must contain exactly 1443 items")
    eligible: list[dict[str, Any]] = []
    previous_manifest: tuple[str, int] | None = None
    for index, row in enumerate(items):
        if not isinstance(row, dict):
            raise ValueError(f"Approved progress manifest row {index} is invalid")
        suite = row.get("suite")
        episode_id = row.get("episode_id")
        if (
            not isinstance(suite, str)
            or not suite
            or not isinstance(episode_id, int)
            or isinstance(episode_id, bool)
            or episode_id < 0
        ):
            raise ValueError(f"Approved progress manifest row {index} identity is invalid")
        order = (suite, episode_id)
        if previous_manifest is not None and previous_manifest >= order:
            raise ValueError("Approved progress manifest identities are missing, duplicated, or reordered")
        previous_manifest = order
        key = f"{suite}/{episode_id:04d}"
        if key not in base_by_key:
            raise ValueError(f"Approved progress manifest contains an unknown episode {key}")
        annotation_path = Path(row.get("annotation", "")).expanduser().resolve()
        annotation_sha256 = row.get("annotation_sha256")
        if (
            row.get("training_eligible") is not True
            or row.get("final_status") != "accepted"
            or not annotation_path.is_file()
            or not isinstance(annotation_sha256, str)
            or _SHA256.fullmatch(annotation_sha256) is None
            or file_sha256(annotation_path) != annotation_sha256
        ):
            raise ValueError(f"Approved manifest row has invalid annotation authentication for {key}")
        if key in approval_by_key:
            item = approval_by_key[key]
            if (
                row.get("annotation_approval_decision") != "approved"
                or row.get("annotation_approval_output") != str(annotation_path)
                or row.get("annotation_approval_output_sha256") != annotation_sha256
                or row.get("annotation_approval_source_output") != item["source_output"]
                or row.get("annotation_approval_source_output_sha256") != item["source_sha256"]
                or row.get("annotation_approval_transformation") != UNCERTAINTY_NORMALIZATION
                or str(annotation_path) != item["output"]
                or annotation_sha256 != item["sha256"]
            ):
                raise ValueError(f"Approved manifest row is not bound to the approval decision for {key}")
        eligible.append(row)
    if len(eligible) != EXPECTED_ELIGIBLE_EPISODES:
        raise ValueError("Approved manifest eligible rows disagree with summary")
    return manifest, eligible


def _owner_training_split_group(episodes: list[str], seed: int) -> dict[str, str]:
    ordered = sorted(episodes, key=lambda episode: hashlib.sha256(f"{seed}:{episode}".encode()).hexdigest())
    count = len(ordered)
    if count < 3:
        raise ValueError(f"Owner-approved task group is too small to split: {count}")
    validation = max(1, round(count * 0.1))
    test = max(1, round(count * 0.1))
    if validation + test >= count:
        raise ValueError(f"Owner-approved task group cannot produce train/val/test: {count}")
    result = dict.fromkeys(ordered[: count - validation - test], "train")
    result.update(dict.fromkeys(ordered[count - validation - test : count - test], "val"))
    result.update(dict.fromkeys(ordered[count - test :], "test"))
    return result


def _owner_training_fingerprint(items: list[dict[str, Any]]) -> str:
    return hashlib.sha256(
        "\n".join(
            f"{item['episode']}\t{item['split']}\t{item['annotation_sha256']}" for item in items
        ).encode()
    ).hexdigest()


def load_owner_approved_training_manifest(manifest_path: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Authenticate the expanded 1443-episode perception-training manifest."""

    manifest_path = Path(manifest_path).expanduser().resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("format_version") != OWNER_APPROVED_TRAINING_MANIFEST_FORMAT:
        raise ValueError(f"Progress builds require {OWNER_APPROVED_TRAINING_MANIFEST_FORMAT!r}")
    approved_value = manifest.get("approved_manifest")
    approved_sha256 = manifest.get("approved_manifest_sha256")
    if (
        not isinstance(approved_value, str)
        or not approved_value
        or not isinstance(approved_sha256, str)
        or _SHA256.fullmatch(approved_sha256) is None
    ):
        raise ValueError("Owner-approved training manifest approval source is invalid")
    approved_path = Path(approved_value).expanduser()
    if not approved_path.is_absolute():
        approved_path = manifest_path.parent / approved_path
    approved_path = approved_path.resolve()
    if not approved_path.is_file() or file_sha256(approved_path) != approved_sha256:
        raise ValueError("Owner-approved training manifest approval source SHA256 mismatch")
    approved, approved_items = load_approved_progress_manifest(approved_path)
    if (
        manifest.get("release_id") != approved.get("release_id")
        or manifest.get("scope") != approved.get("scope")
        or manifest.get("source_base_manifest") != approved.get("source_base_manifest")
        or manifest.get("source_base_manifest_sha256") != approved.get("source_base_manifest_sha256")
        or manifest.get("annotation_approval_report") != approved.get("annotation_approval_report")
        or manifest.get("annotation_approval_report_sha256") != approved.get("annotation_approval_report_sha256")
        or manifest.get("annotation_release") != approved.get("annotation_release")
        or manifest.get("total") != EXPECTED_TOTAL_EPISODES
        or manifest.get("training_eligible") != EXPECTED_ELIGIBLE_EPISODES
        or manifest.get("excluded") != 0
        or manifest.get("unresolved_review") != 0
        or manifest.get("quality_counts") != {"accepted": EXPECTED_ELIGIBLE_EPISODES, "excluded": 0}
    ):
        raise ValueError("Owner-approved training manifest release identity is invalid")
    split_seed = manifest.get("split_seed")
    if not isinstance(split_seed, int) or isinstance(split_seed, bool):
        raise ValueError("Owner-approved training manifest split seed is invalid")
    if manifest.get("split_protocol") != "episode-level 80/10/10 within each suite/task group":
        raise ValueError("Owner-approved training manifest split protocol is invalid")
    approved_by_key = {f"{item['suite']}/{int(item['episode_id']):04d}": item for item in approved_items}
    items = manifest.get("items")
    if not isinstance(items, list) or len(items) != EXPECTED_ELIGIBLE_EPISODES:
        raise ValueError("Owner-approved training manifest must contain exactly 1443 items")
    previous: tuple[str, int] | None = None
    task_episodes: dict[tuple[str, str], list[str]] = {}
    frame_counts = Counter({"train": 0, "val": 0, "test": 0})
    certain_frame_counts = Counter({"train": 0, "val": 0, "test": 0})
    phase_counts = Counter()
    split_counts = Counter()
    for item in items:
        suite = item.get("suite")
        episode_id = item.get("episode_id")
        if (
            not isinstance(suite, str)
            or not suite
            or not isinstance(episode_id, int)
            or isinstance(episode_id, bool)
            or episode_id < 0
        ):
            raise ValueError("Owner-approved training manifest item identity is invalid")
        order = (suite, episode_id)
        if previous is not None and previous >= order:
            raise ValueError("Owner-approved training manifest items are missing, duplicated, or reordered")
        previous = order
        episode = f"{suite}/{episode_id:04d}"
        approved_item = approved_by_key.get(episode)
        if approved_item is None or item.get("episode") != episode:
            raise ValueError(f"Owner-approved training manifest contains an unknown episode {episode}")
        for field in ("annotation", "annotation_sha256", "final_status", "training_eligible"):
            if item.get(field) != approved_item.get(field):
                raise ValueError(f"Owner-approved training manifest changed approved field {field} for {episode}")
        annotation_path = Path(approved_item["annotation"]).expanduser().resolve()
        annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
        source = annotation.get("source")
        labels = annotation.get("frame_labels")
        if not isinstance(source, dict) or not isinstance(labels, dict):
            raise ValueError(f"Owner-approved training annotation is malformed for {episode}")
        task_name = annotation.get("task_name")
        num_frames = source.get("num_frames")
        hdf5_path = source.get("hdf5_path")
        demo_key = source.get("demo_key")
        fps = source.get("fps")
        phases = labels.get("phases")
        uncertainty = labels.get("uncertainty_mask")
        if (
            annotation.get("episode_id") != episode_id
            or not isinstance(task_name, str)
            or not task_name
            or not isinstance(num_frames, int)
            or num_frames <= 0
            or not isinstance(hdf5_path, str)
            or not Path(hdf5_path).is_file()
            or not isinstance(demo_key, str)
            or not demo_key
            or not isinstance(fps, int | float)
            or isinstance(fps, bool)
            or fps <= 0
            or not isinstance(phases, list)
            or not isinstance(uncertainty, list)
            or len(phases) != num_frames
            or len(uncertainty) != num_frames
            or any(phase not in PHASE_NAMES for phase in phases)
            or any(not isinstance(value, bool) for value in uncertainty)
        ):
            raise ValueError(f"Owner-approved training metadata is invalid for {episode}")
        expected_metadata = {
            "annotation_path": str(annotation_path),
            "hdf5_path": str(Path(hdf5_path).resolve()),
            "demo_key": demo_key,
            "fps": float(fps),
            "task_name": task_name,
            "num_frames": num_frames,
            "uncertain_frames": int(sum(uncertainty)),
            "phase_counts": dict(Counter(phases)),
            "annotation_provenance": annotation.get("provenance"),
            "action_training_eligible": True,
            "source_partition": "owner_approved_1443",
        }
        if any(item.get(field) != value for field, value in expected_metadata.items()):
            raise ValueError(f"Owner-approved training metadata is not derived from {episode}")
        split = item.get("split")
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Owner-approved training split is invalid for {episode}")
        task_episodes.setdefault((suite, task_name), []).append(episode)
        split_counts[split] += 1
        frame_counts[split] += num_frames
        certain_frame_counts[split] += num_frames - int(sum(uncertainty))
        phase_counts.update(phases)
    expected_splits: dict[str, str] = {}
    for episodes_for_task in task_episodes.values():
        expected_splits.update(_owner_training_split_group(episodes_for_task, split_seed))
    if any(item["split"] != expected_splits[item["episode"]] for item in items):
        raise ValueError("Owner-approved training manifest split assignment is not deterministic")
    expected_counts = {
        "splits": dict(split_counts),
        "frames": dict(frame_counts),
        "certain_frames": dict(certain_frame_counts),
        "phases": dict(phase_counts),
        "task_groups": len(task_episodes),
    }
    if manifest.get("counts") != expected_counts:
        raise ValueError("Owner-approved training manifest counts are invalid")
    if manifest.get("manifest_sha256") != _owner_training_fingerprint(items):
        raise ValueError("Owner-approved training manifest fingerprint is invalid")
    return manifest, items


def _role_source(step: dict[str, Any], role: str) -> str:
    if role in {"primary", "fixture"}:
        source = step["object_name"]
    elif role == "goal":
        source = step["destination_name"]
    else:
        raise ValueError(f"Unsupported progress role: {role}")
    if not isinstance(source, str) or not source:
        raise ValueError(f"Progress role {role} has no source name in primitive {step['primitive_id']}")
    return source


def build_progress_sidecar(
    *, manifest_path: str | Path, libero_root: str | Path, aliases_path: str | Path, output_dir: str | Path
) -> ProgressSidecar:
    manifest_path = Path(manifest_path).expanduser().resolve()
    libero_root = Path(libero_root).expanduser().resolve()
    aliases_path = Path(aliases_path).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(f"Progress sidecar output already exists: {output_dir}")

    manifest, episodes = load_owner_approved_training_manifest(manifest_path)
    aliases = load_role_aliases(aliases_path)
    used_aliases: set[tuple[str, str, str]] = set()
    primitive_to_id = {name: index for index, name in enumerate(PRIMITIVE_NAMES)}
    phase_to_id = {name: index for index, name in enumerate(PHASE_NAMES)}
    arrays: dict[str, list[np.ndarray]] = {name: [] for name in ARRAY_SPECS}
    sample_ids: list[str] = []
    annotation_hashes: list[tuple[str, str]] = []
    mapping_audit: dict[tuple[str, str, str, str, str, int], Counter[str]] = {}
    metainfo_cache: dict[str, dict[str, Any]] = {}

    with ExitStack() as stack:
        hdf5_handles: dict[str, h5py.File] = {}
        for episode_index, item in enumerate(episodes):
            if item.get("final_status") != "accepted":
                raise ValueError(f"Eligible episode is not accepted: {item}")
            annotation_path = Path(item["annotation"]).expanduser().resolve()
            annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
            episode_name = f"{item['suite']}/{int(item['episode_id']):04d}"
            if annotation["episode_id"] != int(item["episode_id"]):
                raise ValueError(f"Annotation identity mismatch for {episode_name}")
            source = annotation["source"]
            task = annotation["task_name"]
            demo_key = source["demo_key"]
            num_frames = int(source["num_frames"])
            annotation_hashes.append((episode_name, file_sha256(annotation_path)))

            hdf5_path = str(Path(source["hdf5_path"]).expanduser().resolve())
            if hdf5_path not in hdf5_handles:
                hdf5_handles[hdf5_path] = stack.enter_context(h5py.File(hdf5_path, "r"))
            action_rows = int(hdf5_handles[hdf5_path][f"data/{demo_key}/actions"].shape[0])
            if action_rows != num_frames:
                raise ValueError(f"Action/annotation frame mismatch for {episode_name}: {action_rows} != {num_frames}")
            eligible_rows = num_frames - ACTION_HORIZON + 1
            if eligible_rows <= 0:
                raise ValueError(f"Episode is shorter than action horizon: {episode_name}")

            metainfo_path = libero_root / item["suite"] / "metainfo.json"
            metainfo_key = str(metainfo_path)
            if metainfo_key not in metainfo_cache:
                metainfo_cache[metainfo_key] = json.loads(metainfo_path.read_text(encoding="utf-8"))
            demo = metainfo_cache[metainfo_key][task][demo_key]
            frame_boxes = demo["exo_boxes"]
            if len(frame_boxes) != num_frames:
                raise ValueError(f"Metadata/annotation frame mismatch for {episode_name}")
            initial_boxes = frame_boxes[0]
            candidates = sorted(initial_boxes)
            if not candidates or len(candidates) > MAX_SLOTS:
                raise ValueError(f"Initial address count outside 1..{MAX_SLOTS} for {episode_name}: {len(candidates)}")
            for candidate in candidates:
                object_id, box = initial_boxes[candidate]
                if not isinstance(object_id, int) or len(box) != 4 or not np.isfinite(box).all():
                    raise ValueError(f"Malformed initial object address for {episode_name}/{candidate}")
            task_nouns = [str(noun) for noun in demo["task_nouns"]]

            plan = annotation["plan"]
            plan_by_id = {step["primitive_id"]: step for step in plan}
            if len(plan_by_id) != len(plan):
                raise ValueError(f"Duplicate primitive IDs for {episode_name}")
            step_labels: dict[str, tuple[int, int, int, np.ndarray, np.ndarray]] = {}
            for step in plan:
                primitive_type = step["primitive_type"]
                if primitive_type not in primitive_to_id or step["phase"] != PRIMITIVE_PHASE[primitive_type]:
                    raise ValueError(f"Primitive taxonomy mismatch for {episode_name}/{step['primitive_id']}")
                skill_id = int(step["skill_id"])
                if skill_id not in {0, 1}:
                    raise ValueError(f"Skill ID outside two-skill contract for {episode_name}: {skill_id}")
                routing_roles = tuple(step["routing_roles"])
                unknown_roles = set(routing_roles) - {*ROLE_NAMES, "gripper"}
                if unknown_roles:
                    raise ValueError(f"Unknown routing roles for {episode_name}: {sorted(unknown_roles)}")
                role_object_ids = np.full(len(ROLE_NAMES), -1, dtype=np.int32)
                role_valid = np.zeros(len(ROLE_NAMES), dtype=np.bool_)
                for role_index, role in enumerate(ROLE_NAMES):
                    if role not in routing_roles:
                        continue
                    source_name = _role_source(step, role)
                    object_id, resolved, selector = resolve_role_address(
                        task=task,
                        role=role,
                        source=source_name,
                        candidates=candidates,
                        task_nouns=task_nouns,
                        initial_boxes=initial_boxes,
                        aliases=aliases,
                        used_aliases=used_aliases,
                    )
                    role_object_ids[role_index] = object_id
                    role_valid[role_index] = True
                    audit_key = (task, role, source_name, selector, resolved, object_id)
                    mapping_audit.setdefault(audit_key, Counter())[episode_name] += 1
                step_labels[step["primitive_id"]] = (
                    primitive_to_id[primitive_type],
                    skill_id,
                    phase_to_id[step["phase"]],
                    role_object_ids,
                    role_valid,
                )

            labels = annotation["frame_labels"]
            for name in ("phases", "primitive_ids", "routing_roles", "uncertainty_mask"):
                if len(labels[name]) != num_frames:
                    raise ValueError(f"Frame-label length mismatch for {episode_name}/{name}")
            primitive_ids = np.empty(eligible_rows, dtype=np.uint8)
            skill_ids = np.empty(eligible_rows, dtype=np.uint8)
            phase_ids = np.empty(eligible_rows, dtype=np.uint8)
            role_object_ids = np.empty((eligible_rows, len(ROLE_NAMES)), dtype=np.int32)
            role_valid = np.empty((eligible_rows, len(ROLE_NAMES)), dtype=np.bool_)
            for frame in range(eligible_rows):
                primitive_key = labels["primitive_ids"][frame]
                if primitive_key not in step_labels:
                    raise ValueError(f"Unknown frame primitive for {episode_name}/{frame}: {primitive_key}")
                step = plan_by_id[primitive_key]
                if labels["phases"][frame] != step["phase"]:
                    raise ValueError(f"Frame phase disagrees with primitive for {episode_name}/{frame}")
                if tuple(labels["routing_roles"][frame]) != tuple(step["routing_roles"]):
                    raise ValueError(f"Frame routing roles disagree with primitive for {episode_name}/{frame}")
                primitive_ids[frame], skill_ids[frame], phase_ids[frame], role_object_ids[frame], role_valid[frame] = (
                    step_labels[primitive_key]
                )

            transition = progress_transition_mask(
                np.zeros(eligible_rows, dtype=np.int32),
                primitive_ids,
                skill_ids,
                role_object_ids,
                role_valid,
            )
            completion = phase_ids == phase_to_id["complete"]
            arrays["episode_indices"].append(np.full(eligible_rows, episode_index, dtype=np.int32))
            arrays["frame_indices"].append(np.arange(eligible_rows, dtype=np.int32))
            arrays["primitive_ids"].append(primitive_ids)
            arrays["skill_ids"].append(skill_ids)
            arrays["phase_ids"].append(phase_ids)
            arrays["transition"].append(transition)
            arrays["completion"].append(completion)
            arrays["role_object_ids"].append(role_object_ids)
            arrays["role_valid"].append(role_valid)
            arrays["uncertainty"].append(np.asarray(labels["uncertainty_mask"][:eligible_rows], dtype=np.bool_))
            sample_ids.extend(f"{item['suite']}/{task}/{demo_key}/{frame}" for frame in range(eligible_rows))

    unused_aliases = declared_alias_keys(aliases) - used_aliases
    if unused_aliases:
        raise ValueError(f"Declared task-scoped aliases were not exercised: {sorted(unused_aliases)}")
    mapping_outcomes: dict[tuple[str, str, str], set[tuple[str, str, int]]] = {}
    for task, role, source, selector, resolved, object_id in mapping_audit:
        mapping_outcomes.setdefault((task, role, source), set()).add((selector, resolved, object_id))
    ambiguous_mappings = {key: outcomes for key, outcomes in mapping_outcomes.items() if len(outcomes) != 1}
    if ambiguous_mappings:
        raise ValueError(f"Role address mappings change across episodes: {ambiguous_mappings}")
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Progress sidecar sample IDs are not unique")
    concatenated = {name: np.concatenate(values, axis=0) for name, values in arrays.items()}
    rows = len(sample_ids)
    if any(array.shape[0] != rows for array in concatenated.values()):
        raise ValueError("Progress sidecar arrays do not share one sample row order")

    output_dir.mkdir(parents=True, exist_ok=False)
    sample_path = output_dir / "sample_ids.txt"
    sample_path.write_text("\n".join(sample_ids) + "\n", encoding="utf-8")
    file_records: dict[str, dict[str, Any]] = {"sample_ids.txt": {"rows": rows, "sha256": file_sha256(sample_path)}}
    for name, (filename, dtype, tail_shape) in ARRAY_SPECS.items():
        array = concatenated[name]
        expected_shape = (rows, *tail_shape)
        if array.shape != expected_shape or array.dtype != dtype:
            raise ValueError(f"Exporter produced invalid {name}: {array.shape}/{array.dtype}")
        path = output_dir / filename
        np.save(path, array, allow_pickle=False)
        file_records[filename] = {
            "dtype": dtype.name,
            "sha256": file_sha256(path),
            "shape": list(expected_shape),
        }

    mapping_records = [
        {
            "task": task,
            "role": role,
            "source": source,
            "selector": selector,
            "resolved": resolved,
            "object_id": object_id,
            "episodes": len(episode_counts),
            "uses": int(sum(episode_counts.values())),
        }
        for (task, role, source, selector, resolved, object_id), episode_counts in sorted(mapping_audit.items())
    ]
    report = {
        "status": "PASS",
        "format_version": FORMAT_VERSION,
        "schema_sha256": schema_sha256(),
        "manifest_sha256": file_sha256(manifest_path),
        "aliases_sha256": file_sha256(aliases_path),
        "annotation_set_sha256": _json_sha256(annotation_hashes),
        "action_horizon": ACTION_HORIZON,
        "total_manifest_episodes": manifest["total"],
        "eligible_episodes": manifest["training_eligible"],
        "excluded_episodes": manifest["excluded"],
        "annotation_approval_report_sha256": manifest["annotation_approval_report_sha256"],
        "rows": rows,
        "roles": list(ROLE_NAMES),
        "phase_vocabulary": list(PHASE_NAMES),
        "primitive_vocabulary": list(PRIMITIVE_NAMES),
        "skill_vocabulary_size": 2,
        "transition_semantics": TRANSITION_SEMANTICS,
        "completion_semantics": COMPLETION_SEMANTICS,
        "address_semantics": ADDRESS_SEMANTICS,
        "future_frame_inputs": False,
        "mapping_records": mapping_records,
        "mapping_unique": True,
        "declared_aliases": len(declared_alias_keys(aliases)),
        "used_aliases": len(used_aliases),
        "files": file_records,
    }
    (output_dir / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return ProgressSidecar(output_dir)


def audit_progress_sidecar(
    directory: str | Path,
    *,
    manifest_path: str | Path,
    libero_root: str | Path,
    aliases_path: str | Path,
) -> dict[str, Any]:
    sidecar = ProgressSidecar(directory)
    manifest_path = Path(manifest_path).expanduser().resolve()
    aliases_path = Path(aliases_path).expanduser().resolve()
    if sidecar.report["manifest_sha256"] != file_sha256(manifest_path):
        raise ValueError("Progress sidecar manifest hash does not match the audited source")
    if sidecar.report["aliases_sha256"] != file_sha256(aliases_path):
        raise ValueError("Progress sidecar alias hash does not match the audited source")

    with tempfile.TemporaryDirectory(prefix="progress-sidecar-audit-") as temporary:
        rebuilt = build_progress_sidecar(
            manifest_path=manifest_path,
            libero_root=libero_root,
            aliases_path=aliases_path,
            output_dir=Path(temporary) / "rebuilt",
        )
        if sidecar.sample_ids != rebuilt.sample_ids:
            raise ValueError("Progress sidecar sample IDs differ from a source-data rebuild")
        for name in ARRAY_SPECS:
            if not np.array_equal(sidecar.array(name), rebuilt.array(name)):
                raise ValueError(f"Progress sidecar {name} differs from a source-data rebuild")
        audited_fields = (
            "annotation_set_sha256",
            "mapping_records",
            "mapping_unique",
            "future_frame_inputs",
            "transition_semantics",
            "completion_semantics",
            "address_semantics",
        )
        for field in audited_fields:
            if sidecar.report[field] != rebuilt.report[field]:
                raise ValueError(f"Progress sidecar report field {field} differs from a source-data rebuild")
    return {
        "status": "PASS",
        "format_version": sidecar.report["format_version"],
        "schema_sha256": sidecar.report["schema_sha256"],
        "eligible_episodes": sidecar.report["eligible_episodes"],
        "rows": len(sidecar.sample_ids),
        "mapping_unique": sidecar.report["mapping_unique"],
        "future_frame_inputs": sidecar.report["future_frame_inputs"],
        "declared_aliases": sidecar.report["declared_aliases"],
        "used_aliases": sidecar.report["used_aliases"],
    }
