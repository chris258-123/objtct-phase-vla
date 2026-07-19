import hashlib
import json
import struct

import flax.nnx as nnx
import jax.numpy as jnp
import numpy as np
import pytest

import openpi.shared.nnx_utils as nnx_utils
from openpi.training import evidence


class _TinyModule(nnx.Module):
    def __init__(self):
        self.trainable = nnx.Param(jnp.asarray([[1.0, 2.0]], dtype=jnp.float32))
        self.frozen = nnx.Param(jnp.asarray([99.0], dtype=jnp.float32))


class _BlockModule(nnx.Module):
    def __init__(self):
        self.weight = nnx.Param(jnp.asarray([7.0], dtype=jnp.float32))


class _NestedModule(nnx.Module):
    def __init__(self):
        self.block = _BlockModule()


def test_trainable_fingerprint_is_sorted_and_filter_scoped():
    expected = evidence.fingerprint_named_arrays(
        {
            "z": jnp.asarray([3], dtype=jnp.int32),
            "a": jnp.asarray([[1.0, 2.0]], dtype=jnp.float32),
        }
    )
    reordered = evidence.fingerprint_named_arrays(
        {
            "a": jnp.asarray([[1.0, 2.0]], dtype=jnp.float32),
            "z": jnp.asarray([3], dtype=jnp.int32),
        }
    )
    assert expected == reordered

    params = nnx.state(_TinyModule())
    actual = evidence.fingerprint_trainable_params(
        params,
        nnx.All(nnx.Param, nnx_utils.PathRegex("trainable")),
    )
    assert actual == evidence.fingerprint_named_arrays({"trainable": params["trainable"].value})
    assert actual["leaf_count"] == 1
    assert actual["element_count"] == 2
    assert actual["byte_count"] == 8


def test_trainable_fingerprint_v1_encoding_is_frozen():
    payload = np.asarray([1.0, 2.0], dtype="<f4").tobytes()
    encoded = b"openpi.trainable-params-v1\0"
    for field in (b"x", b"float32"):
        encoded += struct.pack("<Q", len(field)) + field
    encoded += struct.pack("<Q", 1) + struct.pack("<Q", 2)
    encoded += struct.pack("<Q", len(payload)) + payload
    expected = hashlib.sha256(encoded).hexdigest()
    assert evidence.fingerprint_named_arrays({"x": np.asarray([1.0, 2.0], dtype=np.float32)})["sha256"] == expected


def test_trainable_fingerprint_binds_dtype_shape_and_payload():
    base = evidence.fingerprint_named_arrays({"x": np.asarray([0, 2], dtype=np.uint8)})["sha256"]
    assert evidence.fingerprint_named_arrays({"y": np.asarray([0, 2], dtype=np.uint8)})["sha256"] != base
    assert evidence.fingerprint_named_arrays({"x": np.asarray([0, 2], dtype=np.uint16)})["sha256"] != base
    assert evidence.fingerprint_named_arrays({"x": np.asarray([[0, 2]], dtype=np.uint8)})["sha256"] != base
    assert evidence.fingerprint_named_arrays({"x": np.asarray([1, 2], dtype=np.uint8)})["sha256"] != base


def test_trainable_fingerprint_canonicalizes_layout_and_bfloat16():
    noncontiguous = np.arange(24, dtype=np.float32).reshape(3, 8)[:, ::2]
    contiguous = np.ascontiguousarray(noncontiguous)
    assert not noncontiguous.flags.c_contiguous
    assert evidence.fingerprint_named_arrays({"x": noncontiguous}) == evidence.fingerprint_named_arrays(
        {"x": contiguous}
    )

    bfloat16 = jnp.asarray([1.0, 2.0], dtype=jnp.bfloat16)
    fingerprint = evidence.fingerprint_named_arrays({"x": bfloat16})
    assert fingerprint["leaf_count"] == 1
    assert fingerprint["element_count"] == 2
    assert fingerprint["byte_count"] == 4


def test_trainable_fingerprint_uses_canonical_nnx_paths():
    params = nnx.state(_NestedModule())
    actual = evidence.fingerprint_trainable_params(params, nnx.Param)
    expected = evidence.fingerprint_named_arrays({"block/weight": np.asarray([7.0], dtype=np.float32)})
    assert actual == expected


def test_trainable_fingerprint_rejects_non_finite_values():
    with pytest.raises(ValueError, match="non-finite"):
        evidence.fingerprint_named_arrays({"x": np.asarray([np.nan], dtype=np.float32)})


def test_jsonl_writer_preserves_full_precision_and_refuses_replacement(tmp_path):
    output = tmp_path / "evidence.jsonl"
    metrics = evidence.finite_scalar_metrics({"loss": jnp.asarray(1.234567, dtype=jnp.float32)})
    with evidence.JsonlEvidenceWriter(output) as writer:
        writer.write({"metrics": metrics})

    assert json.loads(output.read_text()) == {"metrics": metrics}
    with pytest.raises(FileExistsError):
        evidence.JsonlEvidenceWriter(output)


def test_scalar_metrics_reject_vectors_and_non_finite_values():
    with pytest.raises(ValueError, match="must be scalar"):
        evidence.finite_scalar_metrics({"loss": jnp.ones((2,))})
    with pytest.raises(ValueError, match="non-finite"):
        evidence.finite_scalar_metrics({"loss": jnp.asarray(jnp.inf)})
