import dataclasses
import hashlib
import json
import struct
import subprocess

import flax.nnx as nnx
import jax.numpy as jnp
import numpy as np
import pytest

import openpi.shared.nnx_utils as nnx_utils
from openpi.training import config as _config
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


def _stage1_config(evidence_path):
    return dataclasses.replace(
        _config.get_config("torfa_pi05_libero_stage1"),
        exp_name="provenance-test",
        checkpoint_base_dir="/tmp/stage1-checkpoints",
        evidence_path=str(evidence_path),
        num_workers=0,
        num_train_steps=100,
        log_interval=1,
        save_interval=100,
        overwrite=False,
        resume=False,
        wandb_enabled=False,
        fsdp_devices=1,
    )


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


def test_trainable_frozen_and_full_fingerprints_partition_params():
    params = nnx.state(_TinyModule())
    trainable = evidence.fingerprint_trainable_params(
        params,
        nnx.All(nnx.Param, nnx_utils.PathRegex("trainable")),
    )
    frozen = evidence.fingerprint_frozen_params(params, nnx_utils.PathRegex("frozen"))
    full = evidence.fingerprint_full_params(params)

    assert trainable["scope"] == "trainable"
    assert frozen["scope"] == "frozen"
    assert full["scope"] == "full"
    for name in ("leaf_count", "element_count", "byte_count"):
        assert trainable[name] + frozen[name] == full[name]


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
        assert writer.path == output.resolve()
        writer.write({"metrics": metrics})

    assert json.loads(output.read_text()) == {"metrics": metrics}
    with pytest.raises(FileExistsError):
        evidence.JsonlEvidenceWriter(output)


def test_scalar_metrics_reject_vectors_and_non_finite_values():
    with pytest.raises(ValueError, match="must be scalar"):
        evidence.finite_scalar_metrics({"loss": jnp.ones((2,))})
    with pytest.raises(ValueError, match="non-finite"):
        evidence.finite_scalar_metrics({"loss": jnp.asarray(jnp.inf)})


def test_resolved_train_config_records_every_field_and_stable_filter(tmp_path):
    config = _stage1_config(tmp_path / "evidence.jsonl")
    resolved, digest = evidence.resolved_train_config(config)
    fields = resolved["value"]["fields"]

    assert resolved["schema"] == evidence.RESOLVED_TRAIN_CONFIG_SCHEMA
    assert set(fields) == {field.name for field in dataclasses.fields(config)}
    assert fields["freeze_filter"]["__type__"] == "flax.nnx.filterlib.Not"
    assert fields["freeze_filter"]["predicate"]["fields"]["pattern"]["pattern"].startswith(".*torfa/")
    assert digest == evidence.canonical_json_sha256(resolved)

    equivalent_filter = nnx.Not(nnx_utils.PathRegex(config.freeze_filter.predicate.pattern.pattern))
    equivalent = dataclasses.replace(config, freeze_filter=equivalent_filter)
    assert evidence.resolved_train_config(equivalent) == (resolved, digest)


def test_resolved_train_config_hash_binds_fields_and_rejects_unknown_values(tmp_path):
    config = _stage1_config(tmp_path / "evidence.jsonl")
    _, digest = evidence.resolved_train_config(config)
    _, changed_digest = evidence.resolved_train_config(dataclasses.replace(config, seed=43))
    assert changed_digest != digest

    with pytest.raises(TypeError, match="unsupported value"):
        evidence.canonical_json_sha256({"bad": object()})

    with pytest.raises(ValueError, match="non-finite"):
        evidence.canonical_json_sha256({"bad": float("nan")})

    assert evidence.canonical_json_sha256({"sequence": [1, 2]}) != evidence.canonical_json_sha256({"sequence": (1, 2)})


def test_git_porcelain_parser_accepts_only_plain_paths_and_rejects_renames():
    assert evidence.parse_git_porcelain(b"?? notes.txt\0 M uv.lock\0") == ["notes.txt", "uv.lock"]

    with pytest.raises(RuntimeError, match="Renamed or copied"):
        evidence.parse_git_porcelain(b"R  renamed.py\0original.py\0")
    with pytest.raises(RuntimeError, match="Renamed or copied"):
        evidence.parse_git_porcelain(b"C  copied.py\0original.py\0")
    with pytest.raises(ValueError, match="Malformed"):
        evidence.parse_git_porcelain(b"bad-entry\0")


def _git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def _initialized_git_repo(path):
    _git(path, "init")
    (path / "uv.lock").write_text("baseline\n")
    (path / "model.py").write_text("baseline\n")
    _git(path, "add", "uv.lock", "model.py")
    _git(path, "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-m", "baseline")


def test_provenance_worktree_accepts_only_the_frozen_uv_lock_content(tmp_path, monkeypatch):
    _initialized_git_repo(tmp_path)
    (tmp_path / "uv.lock").write_text("user change\n")
    expected_sha256 = hashlib.sha256((tmp_path / "uv.lock").read_bytes()).hexdigest()
    expected = {"uv.lock": expected_sha256}
    monkeypatch.setattr(evidence, "ALLOWED_DIRTY_FILE_SHA256", expected)

    assert evidence.require_provenance_worktree(tmp_path) == (["uv.lock"], expected)

    (tmp_path / "uv.lock").write_text("different user change\n")
    with pytest.raises(RuntimeError, match="frozen user-owned dirty-file content"):
        evidence.require_provenance_worktree(tmp_path)


@pytest.mark.parametrize("dirty_kind", ["tracked", "untracked", "staged"])
def test_provenance_worktree_rejects_code_changes(tmp_path, dirty_kind):
    _initialized_git_repo(tmp_path)
    (tmp_path / "uv.lock").write_text("user change\n")
    if dirty_kind == "untracked":
        (tmp_path / "new_model.py").write_text("new\n")
    else:
        (tmp_path / "model.py").write_text("changed\n")
        if dirty_kind == "staged":
            _git(tmp_path, "add", "model.py")

    with pytest.raises(RuntimeError, match="requires exactly"):
        evidence.require_provenance_worktree(tmp_path)
