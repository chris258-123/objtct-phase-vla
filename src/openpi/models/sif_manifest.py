"""Static SIF v1 adapter scopes and canonical common-parameter merge."""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import hashlib
import json
import re
from typing import Any, Literal

import flax.traverse_util as traverse_util
import jax
import numpy as np

from openpi.training import evidence

SifV1Variant = Literal["legacy_v1", "sif_v1"]

MANIFEST_SCHEMA = "openpi.sif-v1-common-path-manifest-v1"
ROOT = "torfa"
COMMON_SCOPE = "sif_v1_adapter_common"
LEGACY_SPECIFIC_SCOPE = "sif_v1_adapter_legacy_specific"
SIF_SPECIFIC_SCOPE = "sif_v1_adapter_sif_specific"

COMMON_SUFFIXES = (
    "slot_queries",
    "relation_queries",
    "task_query",
    "key_proj",
    "value_proj",
    "slot_query_proj",
    "slot_update_proj",
    "carry_proj",
    "relation_proj",
    "geometry_proj",
    "relation_query",
    "fusion_query",
    "fusion_key",
    "fusion_value",
    "residual_proj",
    "relevance_head",
)
LEGACY_SPECIFIC_SUFFIXES = ("box_head", "objectness_head")
SIF_SPECIFIC_SUFFIXES = ("background_query", "background_bias", "identity_proj")
TRAINABLE_COMMON_SUFFIXES = (
    "slot_queries",
    "task_query",
    "key_proj",
    "value_proj",
    "slot_query_proj",
    "slot_update_proj",
    "carry_proj",
    "relevance_head",
)


def _canonical_json_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def common_path_manifest() -> dict[str, Any]:
    payload = {
        "schema": MANIFEST_SCHEMA,
        "root": ROOT,
        "common_suffixes": list(COMMON_SUFFIXES),
        "legacy_specific_suffixes": list(LEGACY_SPECIFIC_SUFFIXES),
        "sif_specific_suffixes": list(SIF_SPECIFIC_SUFFIXES),
    }
    return {**payload, "canonical_json_sha256": _canonical_json_sha256(payload)}


@dataclasses.dataclass(frozen=True)
class AdapterPartition:
    common: dict[str, Any]
    specific: dict[str, Any]

    @property
    def scope_names(self) -> tuple[str, str]:
        specific_scope = LEGACY_SPECIFIC_SCOPE if self.variant == "legacy_v1" else SIF_SPECIFIC_SCOPE
        return COMMON_SCOPE, specific_scope

    variant: SifV1Variant


@dataclasses.dataclass(frozen=True)
class ParameterRecord:
    path: str
    shape: tuple[int, ...]
    dtype: str
    value: np.ndarray = dataclasses.field(repr=False, compare=False)


def _matches_suffix(relative_path: str, suffix: str) -> bool:
    return relative_path == suffix or relative_path.startswith(f"{suffix}/")


def _applicable_specific_suffixes(variant: SifV1Variant) -> tuple[str, ...]:
    if variant == "legacy_v1":
        return LEGACY_SPECIFIC_SUFFIXES
    if variant == "sif_v1":
        return SIF_SPECIFIC_SUFFIXES
    raise ValueError(f"Unsupported SIF v1 variant: {variant!r}")


def trainable_adapter_suffixes(variant: SifV1Variant) -> tuple[str, ...]:
    return (*TRAINABLE_COMMON_SUFFIXES, *_applicable_specific_suffixes(variant))


def trainable_adapter_path_pattern(variant: SifV1Variant) -> str:
    suffix_pattern = "|".join(re.escape(suffix) for suffix in trainable_adapter_suffixes(variant))
    return rf".*{ROOT}/(?:{suffix_pattern})(?:/.*)?"


def partition_adapter_params(params: Mapping[str, Any], variant: SifV1Variant) -> AdapterPartition:
    """Partition every leaf below ``torfa`` by the frozen exact-suffix rules."""
    flat = traverse_util.flatten_dict(params, sep="/")
    prefix = f"{ROOT}/"
    common: dict[str, Any] = {}
    specific: dict[str, Any] = {}
    common_counts = dict.fromkeys(COMMON_SUFFIXES, 0)
    specific_suffixes = _applicable_specific_suffixes(variant)
    specific_counts = dict.fromkeys(specific_suffixes, 0)

    for path in sorted(flat):
        if path == ROOT:
            raise ValueError(f"Adapter root {ROOT!r} must be a node, not a parameter leaf")
        if not path.startswith(prefix):
            continue
        relative_path = path[len(prefix) :]
        matches = [("common", suffix) for suffix in COMMON_SUFFIXES if _matches_suffix(relative_path, suffix)]
        matches.extend(("specific", suffix) for suffix in specific_suffixes if _matches_suffix(relative_path, suffix))
        if len(matches) != 1:
            raise ValueError(f"SIF v1 requires exact-one manifest membership for {path!r}, got {len(matches)} matches")
        scope, suffix = matches[0]
        if scope == "common":
            common[path] = flat[path]
            common_counts[suffix] += 1
        else:
            specific[path] = flat[path]
            specific_counts[suffix] += 1

    missing_suffixes = [suffix for suffix, count in (*common_counts.items(), *specific_counts.items()) if count == 0]
    if missing_suffixes:
        raise ValueError(f"SIF v1 manifest suffixes have no parameter leaves: {missing_suffixes}")
    if not common or not specific:
        raise ValueError(f"SIF v1 adapter scopes must be non-empty for {variant}")
    return AdapterPartition(common=common, specific=specific, variant=variant)


def merge_canonical_common_params(
    canonical_legacy_params: Mapping[str, Any],
    target_params: Mapping[str, Any],
    target_variant: SifV1Variant,
) -> dict[str, Any]:
    """Overwrite only target common leaves from the canonical legacy source."""
    canonical = partition_adapter_params(canonical_legacy_params, "legacy_v1")
    target = partition_adapter_params(target_params, target_variant)
    if tuple(canonical.common) != tuple(target.common):
        raise ValueError("Canonical legacy and target common parameter paths differ")

    flat_target = traverse_util.flatten_dict(target_params, sep="/")
    for path in canonical.common:
        source = canonical.common[path]
        destination = target.common[path]
        if source.shape != destination.shape:
            raise ValueError(f"Canonical common shape mismatch at {path}: {source.shape} != {destination.shape}")
        if source.dtype != destination.dtype:
            raise ValueError(f"Canonical common dtype mismatch at {path}: {source.dtype} != {destination.dtype}")
        flat_target[path] = source
    return traverse_util.unflatten_dict(flat_target, sep="/")


def trainable_adapter_paths(params: Mapping[str, Any], variant: SifV1Variant) -> tuple[str, ...]:
    partition = partition_adapter_params(params, variant)
    prefix = f"{ROOT}/"
    paths: list[str] = []
    for suffix in TRAINABLE_COMMON_SUFFIXES:
        paths.extend(sorted(path for path in partition.common if _matches_suffix(path[len(prefix) :], suffix)))
    for suffix in _applicable_specific_suffixes(variant):
        paths.extend(sorted(path for path in partition.specific if _matches_suffix(path[len(prefix) :], suffix)))
    return tuple(paths)


def ordered_parameter_records(
    params: Mapping[str, Any],
    variant: SifV1Variant,
    scope: Literal["common", "specific"],
) -> tuple[ParameterRecord, ...]:
    """Materialize canonical records in manifest-suffix then descendant-path order."""
    partition = partition_adapter_params(params, variant)
    arrays = partition.common if scope == "common" else partition.specific
    suffixes = COMMON_SUFFIXES if scope == "common" else _applicable_specific_suffixes(variant)
    records: list[ParameterRecord] = []
    prefix = f"{ROOT}/"
    for suffix in suffixes:
        paths = sorted(path for path in arrays if _matches_suffix(path[len(prefix) :], suffix))
        for path in paths:
            array = np.asarray(jax.device_get(arrays[path]))
            canonical_dtype = np.dtype(array.dtype).newbyteorder("<")
            canonical_array = np.ascontiguousarray(array.astype(canonical_dtype, copy=False))
            records.append(
                ParameterRecord(
                    path=path,
                    shape=tuple(canonical_array.shape),
                    dtype=canonical_dtype.name,
                    value=canonical_array,
                )
            )
    if len(records) != len(arrays):
        raise ValueError(f"Ordered SIF v1 {scope} records do not cover the declared scope")
    return tuple(records)


def _fingerprint_records(records: tuple[ParameterRecord, ...], *, scope: str) -> dict[str, str | int]:
    return evidence.fingerprint_named_arrays({record.path: record.value for record in records}, scope=scope)


def assert_common_params_identical(
    legacy_params: Mapping[str, Any],
    sif_params: Mapping[str, Any],
) -> tuple[dict[str, str | int], dict[str, str | int]]:
    """Verify exact common path/shape/dtype/value identity and return v1 fingerprints."""
    legacy_records = ordered_parameter_records(legacy_params, "legacy_v1", "common")
    sif_records = ordered_parameter_records(sif_params, "sif_v1", "common")
    for left, right in zip(legacy_records, sif_records, strict=True):
        if (left.path, left.shape, left.dtype) != (right.path, right.shape, right.dtype):
            raise ValueError(f"Common path/shape/dtype mismatch: {left} != {right}")
        if not np.array_equal(left.value, right.value):
            raise ValueError(f"Common value mismatch at {left.path}")
    legacy_fingerprint = _fingerprint_records(legacy_records, scope=COMMON_SCOPE)
    sif_fingerprint = _fingerprint_records(sif_records, scope=COMMON_SCOPE)
    if legacy_fingerprint != sif_fingerprint:
        raise ValueError("Legacy and SIF common fingerprints differ")
    return legacy_fingerprint, sif_fingerprint


def adapter_scope_fingerprints(
    params: Mapping[str, Any], variant: SifV1Variant
) -> tuple[dict[str, str | int], dict[str, str | int]]:
    specific_scope = LEGACY_SPECIFIC_SCOPE if variant == "legacy_v1" else SIF_SPECIFIC_SCOPE
    return (
        _fingerprint_records(ordered_parameter_records(params, variant, "common"), scope=COMMON_SCOPE),
        _fingerprint_records(ordered_parameter_records(params, variant, "specific"), scope=specific_scope),
    )
