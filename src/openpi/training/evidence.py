"""Canonical parameter fingerprints and append-only training evidence."""

from collections.abc import Mapping
import dataclasses
import enum
import hashlib
import json
import math
import os
import pathlib
import re
import struct
import subprocess
from typing import Any

import flax.nnx as nnx
import jax
import numpy as np

TRAINABLE_PARAMS_SCHEMA = "openpi.trainable-params-v1"
TRAINING_EVIDENCE_SCHEMA = "openpi.stage1-training-evidence-v2"
RESOLVED_TRAIN_CONFIG_SCHEMA = "openpi.resolved-train-config-v1"
ALLOWED_DIRTY_FILES = ["uv.lock"]
ALLOWED_DIRTY_FILE_SHA256 = {"uv.lock": "4f70e5e921c973ca3160c769fce446ebe9ddd3d5497bc0bcfe7978fa74ac246c"}


def parse_git_porcelain(status: bytes) -> list[str]:
    paths = []
    for entry_number, entry in enumerate(status.split(b"\0"), start=1):
        if not entry:
            continue
        if len(entry) < 4 or entry[2:3] != b" ":
            raise ValueError(f"Malformed git status entry {entry_number}: {entry!r}")
        if b"R" in entry[:2] or b"C" in entry[:2]:
            raise RuntimeError("Renamed or copied files are not allowed while producing evidence")
        paths.append(entry[3:].decode("utf-8"))
    return sorted(paths)


def require_provenance_worktree(
    repo_dir: str | pathlib.Path = ".",
) -> tuple[list[str], dict[str, str]]:
    repo_dir = pathlib.Path(repo_dir).resolve()
    status = subprocess.check_output(
        ["git", "status", "--porcelain=v1", "-z", "--untracked-files=all"],
        cwd=repo_dir,
    )
    dirty_files = parse_git_porcelain(status)
    if dirty_files != ALLOWED_DIRTY_FILES:
        raise RuntimeError(
            f"Evidence requires exactly the known user-owned dirty files {ALLOWED_DIRTY_FILES}, got {dirty_files}"
        )
    dirty_file_sha256 = {path: file_sha256(repo_dir / path) for path in dirty_files}
    if dirty_file_sha256 != ALLOWED_DIRTY_FILE_SHA256:
        raise RuntimeError(
            "Evidence requires the frozen user-owned dirty-file content "
            f"{ALLOWED_DIRTY_FILE_SHA256}, got {dirty_file_sha256}"
        )
    return dirty_files, dirty_file_sha256


def _type_name(value: object | type) -> str:
    cls = value if isinstance(value, type) else type(value)
    return f"{cls.__module__}.{cls.__qualname__}"


def _canonical_nnx_filter(value: object, path: str) -> dict[str, Any] | None:
    if isinstance(value, nnx.filterlib.Not):
        return {"__type__": _type_name(value), "predicate": _canonical_value(value.predicate, f"{path}.predicate")}
    if isinstance(value, nnx.filterlib.Any | nnx.filterlib.All):
        return {
            "__type__": _type_name(value),
            "predicates": [
                _canonical_value(predicate, f"{path}.predicates[{index}]")
                for index, predicate in enumerate(value.predicates)
            ],
        }
    if isinstance(value, nnx.filterlib.Everything | nnx.filterlib.Nothing):
        return {"__type__": _type_name(value)}
    return None


def _canonical_value(value: Any, path: str) -> Any:
    if value is None:
        return None
    if isinstance(value, enum.Enum):
        return {"__type__": _type_name(value), "name": value.name}
    if isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} contains a non-finite float")
        return value
    if isinstance(value, type):
        return {"__type__": "builtins.type", "value": _type_name(value)}
    if isinstance(value, re.Pattern):
        return {"__type__": "re.Pattern", "pattern": value.pattern, "flags": value.flags}
    if isinstance(value, os.PathLike):
        return {"__type__": _type_name(value), "value": os.fspath(value)}

    nnx_filter = _canonical_nnx_filter(value, path)
    if nnx_filter is not None:
        return nnx_filter
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            "__type__": _type_name(value),
            "fields": {
                field.name: _canonical_value(getattr(value, field.name), f"{path}.{field.name}")
                for field in dataclasses.fields(value)
            },
        }
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError(f"{path} contains a non-string mapping key")
        return {key: _canonical_value(value[key], f"{path}.{key}") for key in sorted(value)}
    if isinstance(value, list | tuple):
        return {
            "__type__": _type_name(value),
            "items": [_canonical_value(item, f"{path}[{index}]") for index, item in enumerate(value)],
        }
    raise TypeError(f"{path} contains unsupported value {value!r} ({_type_name(value)})")


def canonical_json_sha256(value: Any) -> str:
    canonical = _canonical_value(value, "root")
    serialized = json.dumps(canonical, allow_nan=False, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def resolved_train_config(config: Any) -> tuple[dict[str, Any], str]:
    resolved = {
        "schema": RESOLVED_TRAIN_CONFIG_SCHEMA,
        "version": 1,
        "value": _canonical_value(config, "config"),
    }
    return resolved, canonical_json_sha256(resolved)


def _length_prefixed(value: bytes) -> bytes:
    return struct.pack("<Q", len(value)) + value


def _path_string(path: tuple[Any, ...] | str) -> str:
    parts = path if isinstance(path, tuple) else (path,)
    encoded_parts = []
    for part in parts:
        if isinstance(part, bool) or not isinstance(part, str | int):
            raise TypeError(f"Unsupported NNX path component {part!r}")
        encoded = str(part)
        if not encoded or "/" in encoded:
            raise ValueError(f"NNX path component is not canonical: {part!r}")
        encoded_parts.append(encoded)
    return "/".join(encoded_parts)


def fingerprint_named_arrays(arrays: Mapping[str, Any], *, scope: str = "trainable") -> dict[str, str | int]:
    """Hash named arrays with a deterministic path/dtype/shape/payload encoding."""
    digest = hashlib.sha256(TRAINABLE_PARAMS_SCHEMA.encode("ascii") + b"\0")
    element_count = 0
    byte_count = 0

    for path in sorted(arrays):
        if not path:
            raise ValueError("Parameter paths must be non-empty")
        array = np.asarray(jax.device_get(arrays[path]))
        try:
            finite = np.isfinite(array)
        except TypeError as error:
            raise TypeError(f"Parameter {path!r} has unsupported dtype {array.dtype}") from error
        if not bool(np.all(finite)):
            raise ValueError(f"Parameter {path!r} contains a non-finite value")

        canonical_dtype = np.dtype(array.dtype).newbyteorder("<")
        canonical_array = np.ascontiguousarray(array.astype(canonical_dtype, copy=False))
        path_bytes = path.encode("utf-8")
        dtype_bytes = canonical_dtype.name.encode("ascii")
        payload = canonical_array.tobytes(order="C")
        digest.update(_length_prefixed(path_bytes))
        digest.update(_length_prefixed(dtype_bytes))
        digest.update(struct.pack("<Q", canonical_array.ndim))
        for dimension in canonical_array.shape:
            digest.update(struct.pack("<Q", dimension))
        digest.update(_length_prefixed(payload))

        element_count += canonical_array.size
        byte_count += len(payload)

    return {
        "schema": TRAINABLE_PARAMS_SCHEMA,
        "version": 1,
        "algorithm": "sha256",
        "scope": scope,
        "sha256": digest.hexdigest(),
        "leaf_count": len(arrays),
        "element_count": int(element_count),
        "byte_count": byte_count,
    }


def fingerprint_filtered_params(
    params: nnx.State,
    param_filter: nnx.filterlib.Filter,
    *,
    scope: str,
) -> dict[str, str | int]:
    """Fingerprint exactly the parameter leaves selected by ``param_filter``."""
    flat_state = params.filter(param_filter).flat_state()
    arrays = {
        _path_string(path): variable.value if hasattr(variable, "value") else variable
        for path, variable in flat_state.items()
    }
    if len(arrays) != len(flat_state):
        raise ValueError("Trainable parameter paths are not unique after canonicalization")
    return fingerprint_named_arrays(arrays, scope=scope)


def fingerprint_trainable_params(
    params: nnx.State,
    trainable_filter: nnx.filterlib.Filter,
) -> dict[str, str | int]:
    return fingerprint_filtered_params(params, trainable_filter, scope="trainable")


def fingerprint_frozen_params(
    params: nnx.State,
    freeze_filter: nnx.filterlib.Filter,
) -> dict[str, str | int]:
    return fingerprint_filtered_params(params, nnx.All(nnx.Param, freeze_filter), scope="frozen")


def fingerprint_full_params(params: nnx.State) -> dict[str, str | int]:
    return fingerprint_filtered_params(params, nnx.Param, scope="full")


def file_sha256(path: str | pathlib.Path) -> str:
    digest = hashlib.sha256()
    with pathlib.Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def config_norm_stats_sha256(config: Any) -> str:
    assets_dir = config.data.assets.assets_dir or str(config.assets_dirs)
    asset_id = config.data.assets.asset_id or config.data.repo_id
    if asset_id is None:
        raise ValueError("Resolved training config has no norm-stats asset ID")
    return file_sha256(pathlib.Path(assets_dir).expanduser() / asset_id / "norm_stats.json")


def finite_scalar_metrics(info: Mapping[str, Any]) -> dict[str, float]:
    """Convert raw device scalars to full-precision finite JSON numbers."""
    metrics: dict[str, float] = {}
    for name in sorted(info):
        value = np.asarray(jax.device_get(info[name]))
        if value.shape != ():
            raise ValueError(f"Training metric {name!r} must be scalar, got shape {value.shape}")
        scalar = float(value)
        if not math.isfinite(scalar):
            raise ValueError(f"Training metric {name!r} is non-finite")
        metrics[name] = scalar
    return metrics


class JsonlEvidenceWriter:
    """Write one validated JSON object per line without replacing existing evidence."""

    def __init__(self, path: str | pathlib.Path):
        self.path = pathlib.Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("x", encoding="utf-8", newline="\n")

    def write(self, record: Mapping[str, Any]) -> None:
        line = json.dumps(record, allow_nan=False, separators=(",", ":"), sort_keys=True)
        self._file.write(line + "\n")
        self._file.flush()

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> "JsonlEvidenceWriter":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
