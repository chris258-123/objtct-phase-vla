"""Canonical parameter fingerprints and append-only training evidence."""

from collections.abc import Mapping
import hashlib
import json
import math
import pathlib
import struct
from typing import Any

import flax.nnx as nnx
import jax
import numpy as np

TRAINABLE_PARAMS_SCHEMA = "openpi.trainable-params-v1"
TRAINING_EVIDENCE_SCHEMA = "openpi.stage1-training-evidence-v1"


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


def fingerprint_named_arrays(arrays: Mapping[str, Any]) -> dict[str, str | int]:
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
        "scope": "trainable",
        "sha256": digest.hexdigest(),
        "leaf_count": len(arrays),
        "element_count": int(element_count),
        "byte_count": byte_count,
    }


def fingerprint_trainable_params(
    params: nnx.State,
    trainable_filter: nnx.filterlib.Filter,
) -> dict[str, str | int]:
    """Fingerprint exactly the parameter leaves selected by ``trainable_filter``."""
    flat_state = params.filter(trainable_filter).flat_state()
    arrays = {
        _path_string(path): variable.value if hasattr(variable, "value") else variable
        for path, variable in flat_state.items()
    }
    if len(arrays) != len(flat_state):
        raise ValueError("Trainable parameter paths are not unique after canonicalization")
    return fingerprint_named_arrays(arrays)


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
        self.path = pathlib.Path(path)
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
