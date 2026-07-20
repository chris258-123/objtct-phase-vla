import copy
import hashlib
import json

import flax.nnx as nnx
import flax.traverse_util as traverse_util
import jax.numpy as jnp
import numpy as np
import pytest

from openpi.models import sif
from openpi.models import sif_manifest
from openpi.models import torfa


def _params(module):
    return nnx.state(module, nnx.Param).to_pure_dict()


def test_manifest_has_frozen_order_and_canonical_digest():
    manifest = sif_manifest.common_path_manifest()
    assert manifest["schema"] == "openpi.sif-v1-common-path-manifest-v1"
    assert manifest["root"] == "torfa"
    assert tuple(manifest["common_suffixes"]) == sif_manifest.COMMON_SUFFIXES
    assert tuple(manifest["legacy_specific_suffixes"]) == ("box_head", "objectness_head")
    assert tuple(manifest["sif_specific_suffixes"]) == ("background_query", "background_bias", "identity_proj")
    assert sif_manifest.TRAINABLE_COMMON_SUFFIXES == (
        "slot_queries",
        "task_query",
        "key_proj",
        "value_proj",
        "slot_query_proj",
        "slot_update_proj",
        "carry_proj",
        "relevance_head",
    )
    payload = {key: value for key, value in manifest.items() if key != "canonical_json_sha256"}
    canonical = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
    assert manifest["canonical_json_sha256"] == hashlib.sha256(canonical).hexdigest()


def test_partitions_have_exact_one_total_membership_and_v1_fingerprints():
    legacy_params = {"torfa": _params(torfa.TorfaPrefix(32, rngs=nnx.Rngs(42)))}
    sif_params = {"torfa": _params(sif.SifPrefix(32, rngs=nnx.Rngs(42)))}
    for params, variant in ((legacy_params, "legacy_v1"), (sif_params, "sif_v1")):
        partition = sif_manifest.partition_adapter_params(params, variant)
        flat = traverse_util.flatten_dict(params, sep="/")
        assert tuple(sorted((*partition.common, *partition.specific))) == tuple(sorted(flat))
        common_fingerprint, specific_fingerprint = sif_manifest.adapter_scope_fingerprints(params, variant)
        assert common_fingerprint["schema"] == "openpi.trainable-params-v1"
        assert specific_fingerprint["schema"] == "openpi.trainable-params-v1"
        assert common_fingerprint["scope"] == "sif_v1_adapter_common"


def test_parameter_records_follow_manifest_suffix_then_descendant_order():
    params = {"torfa": _params(sif.SifPrefix(32, rngs=nnx.Rngs(42)))}
    records = sif_manifest.ordered_parameter_records(params, "sif_v1", "common")
    relative_paths = [record.path.removeprefix("torfa/") for record in records]
    suffix_ranks = [
        next(
            index
            for index, suffix in enumerate(sif_manifest.COMMON_SUFFIXES)
            if path == suffix or path.startswith(f"{suffix}/")
        )
        for path in relative_paths
    ]
    assert suffix_ranks == sorted(suffix_ranks)
    for suffix in sif_manifest.COMMON_SUFFIXES:
        descendants = [path for path in relative_paths if path == suffix or path.startswith(f"{suffix}/")]
        assert descendants == sorted(descendants)
    assert all(record.shape == record.value.shape for record in records)
    assert all(record.dtype == record.value.dtype.name for record in records)


def test_canonical_merge_copies_every_common_leaf_and_preserves_specific_values():
    canonical = {"torfa": _params(torfa.TorfaPrefix(32, rngs=nnx.Rngs(42)))}
    target = {"torfa": _params(sif.SifPrefix(32, rngs=nnx.Rngs(7)))}
    before = sif_manifest.partition_adapter_params(target, "sif_v1")
    before_specific = {path: np.asarray(value).copy() for path, value in before.specific.items()}
    merged = sif_manifest.merge_canonical_common_params(canonical, target, "sif_v1")
    canonical_partition = sif_manifest.partition_adapter_params(canonical, "legacy_v1")
    merged_partition = sif_manifest.partition_adapter_params(merged, "sif_v1")
    for path in canonical_partition.common:
        np.testing.assert_array_equal(canonical_partition.common[path], merged_partition.common[path])
    for path, value in before_specific.items():
        np.testing.assert_array_equal(value, merged_partition.specific[path])
    legacy_fingerprint, sif_fingerprint = sif_manifest.assert_common_params_identical(canonical, merged)
    assert legacy_fingerprint == sif_fingerprint


def test_partition_rejects_unmatched_inapplicable_and_missing_declared_leaves():
    params = {"torfa": _params(sif.SifPrefix(32, rngs=nnx.Rngs(0)))}
    flat = traverse_util.flatten_dict(copy.deepcopy(params), sep="/")
    flat["torfa/undeclared"] = jnp.ones((1,), dtype=jnp.float32)
    with pytest.raises(ValueError, match="exact-one"):
        sif_manifest.partition_adapter_params(traverse_util.unflatten_dict(flat, sep="/"), "sif_v1")
    with pytest.raises(ValueError, match="exact-one"):
        sif_manifest.partition_adapter_params(params, "legacy_v1")

    flat = traverse_util.flatten_dict(copy.deepcopy(params), sep="/")
    del flat["torfa/background_bias"]
    with pytest.raises(ValueError, match="no parameter leaves"):
        sif_manifest.partition_adapter_params(traverse_util.unflatten_dict(flat, sep="/"), "sif_v1")
