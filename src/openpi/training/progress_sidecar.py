"""Strict progress and role-address labels keyed by LIBERO+ sample identity."""

from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import re
import tempfile
from typing import Any

import h5py
import numpy as np

FORMAT_VERSION = "progress_sidecar_v2"
EXPECTED_TOTAL_EPISODES = 1443
EXPECTED_ELIGIBLE_EPISODES = 1330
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
            f"No exact address mapping for {task}/{role}/{source!r}; "
            f"query={candidate_query!r}, relevant={relevant}"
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
        if self.report.get("eligible_episodes") != EXPECTED_ELIGIBLE_EPISODES:
            raise ValueError("Progress sidecar does not contain exactly 1330 eligible episodes")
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
            name: np.load(self.directory / filename, mmap_mode="r")
            for name, (filename, _, _) in ARRAY_SPECS.items()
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
        if not np.array_equal(unique_episode, np.arange(EXPECTED_ELIGIBLE_EPISODES, dtype=np.int32)):
            raise ValueError("Progress sidecar episode indices must be contiguous 0..1329")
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
        if len(set(episode_keys)) != EXPECTED_ELIGIBLE_EPISODES:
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


def _manifest_episodes(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    expected_summary = {
        "total": EXPECTED_TOTAL_EPISODES,
        "training_eligible": EXPECTED_ELIGIBLE_EPISODES,
        "excluded": EXPECTED_EXCLUDED_EPISODES,
        "unresolved_review": 0,
    }
    actual_summary = {key: manifest.get(key) for key in expected_summary}
    if actual_summary != expected_summary:
        raise ValueError(f"Adjudicated manifest summary mismatch: {actual_summary} != {expected_summary}")
    episodes = manifest.get("episodes")
    if not isinstance(episodes, list) or len(episodes) != EXPECTED_TOTAL_EPISODES:
        raise ValueError("Adjudicated manifest must contain exactly 1443 episode records")
    eligible = [episode for episode in episodes if episode.get("training_eligible") is True]
    if len(eligible) != EXPECTED_ELIGIBLE_EPISODES:
        raise ValueError("Adjudicated manifest must contain exactly 1330 eligible records")
    keys = [(episode["suite"], int(episode["episode_id"])) for episode in eligible]
    if len(set(keys)) != len(keys):
        raise ValueError("Adjudicated manifest contains duplicate eligible episode identities")
    return sorted(eligible, key=lambda episode: (episode["suite"], int(episode["episode_id"])))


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

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    episodes = _manifest_episodes(manifest)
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
    file_records: dict[str, dict[str, Any]] = {
        "sample_ids.txt": {"rows": rows, "sha256": file_sha256(sample_path)}
    }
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
        "total_manifest_episodes": EXPECTED_TOTAL_EPISODES,
        "eligible_episodes": EXPECTED_ELIGIBLE_EPISODES,
        "excluded_episodes": EXPECTED_EXCLUDED_EPISODES,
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
