#!/usr/bin/env python3
"""Audit SIF object-capacity requirements over every canonical LIBERO+ train window."""

from __future__ import annotations

import argparse
from collections import Counter
import dataclasses
import hashlib
import json
import math
import pathlib
import subprocess
from typing import Any

from openpi.training import evidence
from openpi.training.libero_plus import LiberoPlusIndex
from openpi.training.libero_plus import LiberoPlusIndexEntry
from openpi.training.libero_plus import LiberoPlusSplitManifest

AUDIT_SCHEMA = "openpi.sif-training-capacity-audit-v2"
SIDECAR_SCHEMA = "openpi.sif-training-capacity-audit-sha256-v2"
AUDIT_VERSION = 2
EXPECTED_TRAIN_WINDOWS = 242_058
EXPECTED_VALIDATION_WINDOWS = 30_078
HISTORY_FRAMES = 3
VIEW_ANNOTATION_KEYS = ("exo_boxes", "ego_boxes")
PERCEPTION_SLOT_CAPACITY = 16
ACTION_SLOT_CAPACITY = 8
WITNESS_LIMIT = 16
CANONICAL_INDEX_SHA256 = "1aeed04a1926d8bc3b29e2a181f76594e224a80b4299cb34c75c936ffc2b0698"
CANONICAL_INDEX_SOURCE_FINGERPRINT = "d9c4bfaa8db82788f98c80108b957c32867654638a32bd126ea774bbffc1df67"
CANONICAL_MANIFEST_SHA256 = "d285b24683760f51b0887afb8870c2c7b6f3578b6387bdd704f6b8fda53d5f78"
CANONICAL_MANIFEST_FINGERPRINT = "fa91f0cff76fde4247f2a63a919f731900b4f747e4240128e8a761d7c220a10f"
CANONICAL_EVALUATION_FINGERPRINT = "d5acbfca866ff1d713ce544f044394d3ece63e19db41c45fd28abb924eac9c73"
_SCRIPT_PATH = pathlib.Path(__file__).resolve()
_REPO_ROOT = _SCRIPT_PATH.parent.parent


def file_sha256(path: str | pathlib.Path) -> str:
    digest = hashlib.sha256()
    with pathlib.Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_identity() -> dict[str, str]:
    return {
        "index_sha256": CANONICAL_INDEX_SHA256,
        "index_source_fingerprint": CANONICAL_INDEX_SOURCE_FINGERPRINT,
        "manifest_sha256": CANONICAL_MANIFEST_SHA256,
        "manifest_fingerprint": CANONICAL_MANIFEST_FINGERPRINT,
        "evaluation_fingerprint": CANONICAL_EVALUATION_FINGERPRINT,
    }


def _require_expected_identity(observed: dict[str, str], expected: dict[str, str]) -> None:
    if observed != expected:
        mismatches = {
            name: {"expected": expected.get(name), "observed": observed.get(name)}
            for name in sorted(set(expected) | set(observed))
            if expected.get(name) != observed.get(name)
        }
        raise ValueError(f"Canonical LIBERO+ identity mismatch: {mismatches}")


def _sample_id(entry: LiberoPlusIndexEntry) -> str:
    return f"{entry.suite}/{entry.task}/{entry.demo}/{entry.frame}"


def _parse_annotation(annotation: Any, field: str) -> dict[int, str]:
    if not isinstance(annotation, dict) or not all(isinstance(name, str) for name in annotation):
        raise ValueError(f"{field} must be an object-name mapping")
    by_id: dict[int, str] = {}
    for name in sorted(annotation):
        value = annotation[name]
        if not isinstance(value, list | tuple) or len(value) != 2:
            raise ValueError(f"Malformed metadata annotation at {field}.{name}: {value!r}")
        object_id, box = value
        if isinstance(object_id, bool) or not isinstance(object_id, int) or object_id <= 0:
            raise ValueError(f"{field}.{name} has invalid positive integer object ID {object_id!r}")
        if (
            not isinstance(box, list | tuple)
            or len(box) != 4
            or any(isinstance(value, bool) or not isinstance(value, int | float) for value in box)
            or not all(math.isfinite(float(value)) for value in box)
        ):
            raise ValueError(f"{field}.{name} has a non-finite or malformed 4-D box")
        if object_id in by_id:
            raise ValueError(
                f"Ambiguous duplicate metadata object ID {object_id} at {field}: {by_id[object_id]!r} and {name!r}"
            )
        by_id[object_id] = name
    return by_id


def _histogram_median(histogram: Counter[int], count: int) -> float:
    lower_rank = (count - 1) // 2
    upper_rank = count // 2
    cumulative = 0
    lower = None
    upper = None
    for value in sorted(histogram):
        cumulative += histogram[value]
        if lower is None and cumulative > lower_rank:
            lower = value
        if cumulative > upper_rank:
            upper = value
            break
    if lower is None or upper is None:
        raise ValueError("Histogram does not contain the declared number of observations")
    return (lower + upper) / 2.0


def _histogram_quantile(histogram: Counter[int], count: int, quantile: float) -> int:
    rank = max(0, math.ceil(quantile * count) - 1)
    cumulative = 0
    for value in sorted(histogram):
        cumulative += histogram[value]
        if cumulative > rank:
            return value
    raise ValueError("Histogram does not contain the declared number of observations")


@dataclasses.dataclass
class _DistributionAccumulator:
    capacity: int
    count: int = 0
    total: int = 0
    histogram: Counter[int] = dataclasses.field(default_factory=Counter)
    maximum: int | None = None
    max_witness_count: int = 0
    max_witness_sample_ids: list[str] = dataclasses.field(default_factory=list)
    overflow_count: int = 0
    overflow_witness_sample_ids: list[str] = dataclasses.field(default_factory=list)

    def add(self, value: int, sample_id: str) -> None:
        self.count += 1
        self.total += value
        self.histogram[value] += 1
        if self.maximum is None or value > self.maximum:
            self.maximum = value
            self.max_witness_count = 1
            self.max_witness_sample_ids = [sample_id]
        elif value == self.maximum:
            self.max_witness_count += 1
            if len(self.max_witness_sample_ids) < WITNESS_LIMIT:
                self.max_witness_sample_ids.append(sample_id)
        if value > self.capacity:
            self.overflow_count += 1
            if len(self.overflow_witness_sample_ids) < WITNESS_LIMIT:
                self.overflow_witness_sample_ids.append(sample_id)

    def summary(self) -> dict[str, Any]:
        if self.count == 0:
            raise ValueError("Training capacity groups must contain at least one window")
        overflow = self.overflow_count
        return {
            "capacity": self.capacity,
            "count": self.count,
            "mean": self.total / self.count,
            "median": _histogram_median(self.histogram, self.count),
            "max": self.maximum,
            "quantiles": {
                "p50": _histogram_quantile(self.histogram, self.count, 0.50),
                "p90": _histogram_quantile(self.histogram, self.count, 0.90),
                "p95": _histogram_quantile(self.histogram, self.count, 0.95),
                "p99": _histogram_quantile(self.histogram, self.count, 0.99),
            },
            "histogram": {str(value): self.histogram[value] for value in sorted(self.histogram)},
            "covered": self.count - overflow,
            "overflow": overflow,
            "exact": self.histogram[self.capacity],
            "coverage": (self.count - overflow) / self.count,
            "max_witness_count": self.max_witness_count,
            "max_witness_sample_ids": self.max_witness_sample_ids,
            "overflow_witness_sample_ids": self.overflow_witness_sample_ids,
        }


@dataclasses.dataclass
class _GroupAccumulator:
    perception: _DistributionAccumulator = dataclasses.field(
        default_factory=lambda: _DistributionAccumulator(PERCEPTION_SLOT_CAPACITY)
    )
    action: _DistributionAccumulator = dataclasses.field(
        default_factory=lambda: _DistributionAccumulator(ACTION_SLOT_CAPACITY)
    )

    def add(self, perception_count: int, action_count: int, sample_id: str) -> None:
        self.perception.add(perception_count, sample_id)
        self.action.add(action_count, sample_id)

    def summary(self) -> dict[str, Any]:
        if self.perception.count != self.action.count:
            raise ValueError("Perception/action capacity accumulators disagree on window count")
        return {
            "windows": self.perception.count,
            "raw_metadata_id_union_kperc16": self.perception.summary(),
            "raw_task_relevant_id_union_kact8": self.action.summary(),
        }


def _split_membership(
    manifest: LiberoPlusSplitManifest,
) -> tuple[dict[tuple[str, str, str], str], dict[tuple[str, str], int]]:
    membership: dict[tuple[str, str, str], str] = {}
    expected_counts: dict[tuple[str, str], int] = {}
    seen_strata: set[tuple[str, str]] = set()
    total_train_demos = 0
    total_validation_demos = 0
    for stratum in manifest.strata:
        key = (stratum.suite, stratum.task)
        if key in seen_strata:
            raise ValueError(f"Manifest contains duplicate stratum {key}")
        seen_strata.add(key)
        train_demos = frozenset(stratum.train_demos)
        validation_demos = frozenset(stratum.validation_demos)
        if len(train_demos) != len(stratum.train_demos) or len(validation_demos) != len(stratum.validation_demos):
            raise ValueError(f"Manifest stratum {key} contains duplicate demo names")
        if train_demos & validation_demos:
            raise ValueError(f"Manifest stratum {key} places demos in both train and validation")
        expected_counts[key] = stratum.train_window_count
        for split, demos in (("train", train_demos), ("validation", validation_demos)):
            for demo in demos:
                demo_key = stratum.suite, stratum.task, demo
                if demo_key in membership:
                    raise ValueError(f"Manifest demo membership is ambiguous for {demo_key}")
                membership[demo_key] = split
        total_train_demos += len(train_demos)
        total_validation_demos += len(validation_demos)
    if total_train_demos != manifest.train_demo_count:
        raise ValueError(f"Manifest train-demo total mismatch: {total_train_demos} != {manifest.train_demo_count}")
    if total_validation_demos != manifest.validation_demo_count:
        raise ValueError(
            f"Manifest validation-demo total mismatch: {total_validation_demos} != {manifest.validation_demo_count}"
        )
    if sum(expected_counts.values()) != manifest.train_window_count:
        raise ValueError("Manifest stratum train-window counts do not sum to the global train-window count")
    return membership, expected_counts


def audit_training_capacity(
    index_path: str | pathlib.Path,
    manifest_path: str | pathlib.Path,
    *,
    expected_train_windows: int = EXPECTED_TRAIN_WINDOWS,
    expected_validation_windows: int = EXPECTED_VALIDATION_WINDOWS,
    expected_identity: dict[str, str] | None = None,
    worktree_provenance: tuple[list[str], dict[str, str]] | None = None,
) -> dict[str, Any]:
    index_path = pathlib.Path(index_path).expanduser().resolve()
    manifest_path = pathlib.Path(manifest_path).expanduser().resolve()
    index_sha256 = file_sha256(index_path)
    manifest_sha256 = file_sha256(manifest_path)
    index = LiberoPlusIndex.load(index_path)
    manifest = LiberoPlusSplitManifest.load(manifest_path)
    observed_identity = {
        "index_sha256": index_sha256,
        "index_source_fingerprint": index.source_fingerprint,
        "manifest_sha256": manifest_sha256,
        "manifest_fingerprint": manifest.manifest_fingerprint,
        "evaluation_fingerprint": manifest.evaluation_fingerprint,
    }
    if expected_identity is not None:
        _require_expected_identity(observed_identity, expected_identity)
    if manifest.index_sha256 != index_sha256:
        raise ValueError(f"Manifest index SHA256 mismatch: {manifest.index_sha256} != {index_sha256}")
    if manifest.index_source_fingerprint != index.source_fingerprint:
        raise ValueError("Manifest and index source fingerprints differ")
    index_contract = (index.action_horizon, index.history_frames, index.max_objects, index.stride)
    manifest_contract = (
        manifest.action_horizon,
        manifest.history_frames,
        manifest.max_objects,
        manifest.stride,
    )
    if index_contract != manifest_contract:
        raise ValueError(f"Manifest and index contracts differ: {manifest_contract} != {index_contract}")
    if index.history_frames != HISTORY_FRAMES:
        raise ValueError(f"Audit requires history_frames={HISTORY_FRAMES}, got {index.history_frames}")
    if manifest.train_window_count != expected_train_windows:
        raise ValueError(
            f"Audit requires exactly {expected_train_windows} train windows, got {manifest.train_window_count}"
        )
    if manifest.validation_window_count != expected_validation_windows:
        raise ValueError(
            f"Audit requires exactly {expected_validation_windows} validation windows, "
            f"got {manifest.validation_window_count}"
        )
    if manifest.train_window_count + manifest.validation_window_count != len(index.entries):
        raise ValueError("Manifest train/validation window totals do not cover the canonical index")

    split_membership, expected_stratum_counts = _split_membership(manifest)
    global_group = _GroupAccumulator()
    suite_groups: dict[str, _GroupAccumulator] = {}
    task_groups: dict[str, _GroupAccumulator] = {}
    observed_stratum_counts: Counter[tuple[str, str]] = Counter()
    seen_sample_ids: set[str] = set()
    seen_index_sample_ids: set[str] = set()
    seen_index_demos: set[tuple[str, str, str]] = set()
    observed_split_counts: Counter[str] = Counter()
    sample_id_digest = hashlib.sha256()
    metainfo_cache: dict[str, dict[str, Any]] = {}
    current_demo_key: tuple[str, str, str, str] | None = None
    current_task_info: dict[str, Any] | None = None
    current_task_nouns: frozenset[str] = frozenset()
    annotation_cache: dict[tuple[int, str], dict[int, str]] = {}

    for entry in index.entries:
        stratum_key = (entry.suite, entry.task)
        demo_key = entry.suite, entry.task, entry.demo
        if demo_key not in split_membership:
            raise ValueError(f"Index demo is absent from manifest membership: {demo_key}")
        index_sample_id = _sample_id(entry)
        if index_sample_id in seen_index_sample_ids:
            raise ValueError(f"Index contains duplicate sample ID {index_sample_id!r}")
        seen_index_sample_ids.add(index_sample_id)
        seen_index_demos.add(demo_key)
        split = split_membership[demo_key]
        observed_split_counts[split] += 1
        if split != "train":
            continue
        sample_id = index_sample_id
        if sample_id in seen_sample_ids:
            raise ValueError(f"Index contains duplicate train sample ID {sample_id!r}")
        if seen_sample_ids:
            sample_id_digest.update(b"\n")
        sample_id_digest.update(sample_id.encode("utf-8"))
        seen_sample_ids.add(sample_id)

        demo_key = (entry.suite, entry.task, entry.demo, entry.metainfo_path)
        if demo_key != current_demo_key:
            if entry.metainfo_path not in metainfo_cache:
                metainfo_cache[entry.metainfo_path] = json.loads(
                    pathlib.Path(entry.metainfo_path).read_text(encoding="utf-8")
                )
            metainfo = metainfo_cache[entry.metainfo_path]
            current_task_info = metainfo[entry.task][entry.demo]
            if not isinstance(current_task_info, dict):
                raise ValueError(f"{sample_id} metadata must be an object")
            task_nouns = current_task_info.get("task_nouns", [])
            if not isinstance(task_nouns, list) or not all(isinstance(noun, str) for noun in task_nouns):
                raise ValueError(f"{sample_id} task_nouns must be a list of strings")
            current_task_nouns = frozenset(task_nouns)
            if len(current_task_nouns) != len(task_nouns):
                raise ValueError(f"{sample_id} task_nouns contains duplicates")
            annotation_cache = {}
            current_demo_key = demo_key
        if current_task_info is None:
            raise RuntimeError("Current demo metadata was not initialized")
        if entry.frame < 0 or entry.frame >= entry.num_frames:
            raise ValueError(f"{sample_id} frame is outside [0, {entry.num_frames})")

        id_to_name: dict[int, str] = {}
        name_to_id: dict[str, int] = {}
        task_relevant_ids: set[int] = set()
        history_indices = [
            max(0, min(entry.num_frames - 1, frame)) for frame in range(entry.frame - 2, entry.frame + 1)
        ]
        for history_offset, source_frame in enumerate(history_indices):
            for annotation_key in VIEW_ANNOTATION_KEYS:
                cache_key = (source_frame, annotation_key)
                if cache_key not in annotation_cache:
                    annotation_frames = current_task_info[annotation_key]
                    if not isinstance(annotation_frames, list) or len(annotation_frames) != entry.num_frames:
                        raise ValueError(f"{sample_id}.{annotation_key} must contain exactly {entry.num_frames} frames")
                    annotation_cache[cache_key] = _parse_annotation(
                        annotation_frames[source_frame],
                        f"{sample_id}.history[{history_offset}].{annotation_key}",
                    )
                for object_id, name in annotation_cache[cache_key].items():
                    if object_id in id_to_name and id_to_name[object_id] != name:
                        raise ValueError(
                            f"Object ID {object_id} changes name within {sample_id}: "
                            f"{id_to_name[object_id]!r} != {name!r}"
                        )
                    if name in name_to_id and name_to_id[name] != object_id:
                        raise ValueError(
                            f"Object name {name!r} changes ID within {sample_id}: {name_to_id[name]} != {object_id}"
                        )
                    id_to_name[object_id] = name
                    name_to_id[name] = object_id
                    if name in current_task_nouns:
                        task_relevant_ids.add(object_id)

        perception_count = len(id_to_name)
        action_count = len(task_relevant_ids)
        task_key = f"{entry.suite}/{entry.task}"
        global_group.add(perception_count, action_count, sample_id)
        suite_groups.setdefault(entry.suite, _GroupAccumulator()).add(perception_count, action_count, sample_id)
        task_groups.setdefault(task_key, _GroupAccumulator()).add(perception_count, action_count, sample_id)
        observed_stratum_counts[stratum_key] += 1

    if len(seen_sample_ids) != expected_train_windows:
        raise ValueError(f"Derived train-window count mismatch: {len(seen_sample_ids)} != {expected_train_windows}")
    if observed_split_counts != Counter(train=expected_train_windows, validation=expected_validation_windows):
        raise ValueError(
            "Derived split-window counts mismatch: "
            f"{dict(observed_split_counts)} != "
            f"{{'train': {expected_train_windows}, 'validation': {expected_validation_windows}}}"
        )
    missing_demos = sorted(set(split_membership) - seen_index_demos)
    if missing_demos:
        raise ValueError(f"Manifest demos are absent from the index: {missing_demos[:3]}")
    if dict(observed_stratum_counts) != expected_stratum_counts:
        mismatches = {
            f"{suite}/{task}": {
                "expected": expected_stratum_counts.get((suite, task), 0),
                "observed": observed_stratum_counts.get((suite, task), 0),
            }
            for suite, task in sorted(set(expected_stratum_counts) | set(observed_stratum_counts))
            if expected_stratum_counts.get((suite, task), 0) != observed_stratum_counts.get((suite, task), 0)
        }
        raise ValueError(f"Derived train-window stratum counts mismatch: {mismatches}")

    groups = {
        "global": global_group.summary(),
        "by_suite": {suite: suite_groups[suite].summary() for suite in sorted(suite_groups)},
        "by_task": {task: task_groups[task].summary() for task in sorted(task_groups)},
    }
    suite_total = sum(group["windows"] for group in groups["by_suite"].values())
    task_total = sum(group["windows"] for group in groups["by_task"].values())
    if suite_total != expected_train_windows or task_total != expected_train_windows:
        raise ValueError(
            f"Grouped train-window totals mismatch: suites={suite_total}, tasks={task_total}, "
            f"expected={expected_train_windows}"
        )

    worktree_identity = None
    if worktree_provenance is not None:
        dirty_files, dirty_file_sha256 = worktree_provenance
        worktree_identity = {"dirty_files": dirty_files, "dirty_file_sha256": dirty_file_sha256}
    metadata_file_sha256 = {
        str(path): file_sha256(path)
        for path in sorted({pathlib.Path(entry.metainfo_path).expanduser().resolve() for entry in index.entries})
    }
    result = {
        "schema": AUDIT_SCHEMA,
        "version": AUDIT_VERSION,
        "identity": {
            "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=_REPO_ROOT, text=True).strip(),
            "script_sha256": file_sha256(_SCRIPT_PATH),
            "index_path": str(index_path),
            "index_sha256": index_sha256,
            "index_source_fingerprint": index.source_fingerprint,
            "manifest_path": str(manifest_path),
            "manifest_sha256": manifest_sha256,
            "manifest_fingerprint": manifest.manifest_fingerprint,
            "evaluation_fingerprint": manifest.evaluation_fingerprint,
            "ordered_train_sample_id_sha256": sample_id_digest.hexdigest(),
            "metadata_file_sha256": metadata_file_sha256,
            "metadata_source_fingerprint": hashlib.sha256(
                json.dumps(metadata_file_sha256, separators=(",", ":"), sort_keys=True).encode("utf-8")
            ).hexdigest(),
            "canonical": {
                "expected": expected_identity,
                "observed": observed_identity,
                "verified": expected_identity is not None,
            },
            "worktree_provenance": worktree_identity,
        },
        "contract": {
            "split": "all index windows whose demo is listed in the matching manifest stratum train_demos",
            "history_frames": HISTORY_FRAMES,
            "views": list(VIEW_ANNOTATION_KEYS),
            "history_boundary": "clip each source frame to [0,num_frames-1]",
            "perception_capacity": PERCEPTION_SLOT_CAPACITY,
            "perception_count": "union of positive metadata instance IDs over three history frames and two views",
            "action_capacity": ACTION_SLOT_CAPACITY,
            "task_relevance": "exact object-name membership in task_nouns",
            "identity_consistency": "an object ID and name must remain bijective within each six-frame-view window",
            "witnesses": (f"exact witness counts plus the first {WITNESS_LIMIT} sample IDs in canonical index order"),
        },
        "hard_gates": {
            "finite": True,
            "unique_train_sample_ids": True,
            "unique_index_sample_ids": len(seen_index_sample_ids) == len(index.entries),
            "complete_demo_membership": seen_index_demos == set(split_membership),
            "train_window_count": len(seen_sample_ids),
            "validation_window_count": observed_split_counts["validation"],
            "stratum_counts_verified": True,
            "group_counts_verified": True,
            "kperc16_overflow_windows": groups["global"]["raw_metadata_id_union_kperc16"]["overflow"],
            "kact8_overflow_windows": groups["global"]["raw_task_relevant_id_union_kact8"]["overflow"],
            **({"canonical_identity_verified": True} if expected_identity is not None else {}),
            **({"worktree_provenance_verified": True} if worktree_provenance is not None else {}),
        },
        "summary": groups,
    }
    json.dumps(result, allow_nan=False, separators=(",", ":"), sort_keys=True)
    return result


def _require_formal_hard_gates(result: dict[str, Any]) -> None:
    hard_gates = result["hard_gates"]
    for name in ("kperc16_overflow_windows", "kact8_overflow_windows"):
        if hard_gates[name] != 0:
            raise ValueError(f"Formal audit requires zero {name}, got {hard_gates[name]}")
    for name in (
        "canonical_identity_verified",
        "worktree_provenance_verified",
        "unique_index_sample_ids",
        "complete_demo_membership",
        "stratum_counts_verified",
        "group_counts_verified",
    ):
        if hard_gates.get(name) is not True:
            raise ValueError(f"Formal audit hard gate failed: {name}")
    if hard_gates["train_window_count"] != EXPECTED_TRAIN_WINDOWS:
        raise ValueError("Formal audit train-window count changed")
    if hard_gates["validation_window_count"] != EXPECTED_VALIDATION_WINDOWS:
        raise ValueError("Formal audit validation-window count changed")


def audit_sidecar_path(output: str | pathlib.Path) -> pathlib.Path:
    return pathlib.Path(f"{pathlib.Path(output)}.sha256")


def _require_repo_external_output(output: pathlib.Path) -> None:
    try:
        output.relative_to(_REPO_ROOT)
    except ValueError:
        return
    raise ValueError(f"Formal audit artifact must be written outside the repository: {output}")


def verify_audit_sidecar(output: str | pathlib.Path) -> dict[str, Any]:
    output = pathlib.Path(output)
    sidecar = audit_sidecar_path(output)
    document = json.loads(sidecar.read_text(encoding="utf-8"))
    expected = {
        "schema": SIDECAR_SCHEMA,
        "version": 1,
        "algorithm": "sha256",
        "output": output.name,
        "output_sha256": file_sha256(output),
    }
    if document != expected:
        raise ValueError(f"Audit SHA256 sidecar mismatch: {document!r} != {expected!r}")
    return document


def write_audit(
    index_path: str | pathlib.Path,
    manifest_path: str | pathlib.Path,
    output: str | pathlib.Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    output = pathlib.Path(output).expanduser().resolve()
    _require_repo_external_output(output)
    sidecar = audit_sidecar_path(output)
    for path in (output, sidecar):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refusing to replace existing audit artifact {path}")
    provenance = evidence.require_provenance_worktree(_REPO_ROOT)
    result = audit_training_capacity(
        index_path,
        manifest_path,
        expected_train_windows=EXPECTED_TRAIN_WINDOWS,
        expected_validation_windows=EXPECTED_VALIDATION_WINDOWS,
        expected_identity=canonical_identity(),
        worktree_provenance=provenance,
    )
    _require_formal_hard_gates(result)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(result, allow_nan=False, separators=(",", ":"), sort_keys=True) + "\n")
    sidecar_document = {
        "schema": SIDECAR_SCHEMA,
        "version": 1,
        "algorithm": "sha256",
        "output": output.name,
        "output_sha256": file_sha256(output),
    }
    with sidecar.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(sidecar_document, allow_nan=False, separators=(",", ":"), sort_keys=True) + "\n")
    verify_audit_sidecar(output)
    return result, sidecar_document


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", default=str(_REPO_ROOT / "assets/libero_plus/index.json"))
    parser.add_argument("--manifest", default=str(_REPO_ROOT / "protocol/manifests/libero_plus_seed42.json"))
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result, sidecar = write_audit(args.index, args.manifest, args.output)
    global_summary = result["summary"]["global"]
    print(
        json.dumps(
            {
                "schema": result["schema"],
                "train_windows": global_summary["windows"],
                "kperc16_max": global_summary["raw_metadata_id_union_kperc16"]["max"],
                "kperc16_overflow": global_summary["raw_metadata_id_union_kperc16"]["overflow"],
                "kact8_max": global_summary["raw_task_relevant_id_union_kact8"]["max"],
                "kact8_overflow": global_summary["raw_task_relevant_id_union_kact8"]["overflow"],
                "output": str(pathlib.Path(args.output).expanduser().resolve()),
                "output_sha256": sidecar["output_sha256"],
            },
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
