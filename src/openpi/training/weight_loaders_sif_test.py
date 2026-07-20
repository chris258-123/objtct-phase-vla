import copy

import flax.nnx as nnx
import flax.traverse_util as traverse_util
import numpy as np
import pytest

from openpi.models import sif
from openpi.training import weight_loaders


def _reference_params():
    return {
        "official": {"weight": np.asarray([1.0, 2.0], dtype=np.float32)},
        "torfa": nnx.state(sif.SifPrefix(32, rngs=nnx.Rngs(0)), nnx.Param).to_pure_dict(),
    }


def test_sif_v1_checkpoint_merge_has_exact_declared_coverage():
    reference = _reference_params()
    loaded = {"official": {"weight": np.asarray([3.0, 4.0], dtype=np.float64)}}
    merged = weight_loaders.merge_sif_v1_checkpoint_params(loaded, reference, "sif_v1")
    np.testing.assert_array_equal(merged["official"]["weight"], np.asarray([3.0, 4.0], dtype=np.float32))
    reference_adapter = traverse_util.flatten_dict(reference["torfa"], sep="/")
    merged_adapter = traverse_util.flatten_dict(merged["torfa"], sep="/")
    assert tuple(reference_adapter) == tuple(merged_adapter)
    for path in reference_adapter:
        np.testing.assert_array_equal(reference_adapter[path], merged_adapter[path])


@pytest.mark.parametrize(
    ("failure", "message"),
    [("missing", "missing"), ("extra", "extra"), ("adapter", "adapter"), ("shape", "shape mismatch")],
)
def test_sif_v1_checkpoint_merge_rejects_noncanonical_tree(failure, message):
    reference = _reference_params()
    loaded = {"official": {"weight": np.asarray([3.0, 4.0], dtype=np.float32)}}
    if failure == "missing":
        loaded = {}
    elif failure == "extra":
        loaded["unexpected"] = np.asarray([0.0], dtype=np.float32)
    elif failure == "adapter":
        loaded["torfa"] = {"background_bias": copy.deepcopy(reference["torfa"]["background_bias"])}
    else:
        loaded["official"]["weight"] = np.asarray([3.0], dtype=np.float32)
    with pytest.raises(ValueError, match=message):
        weight_loaders.merge_sif_v1_checkpoint_params(loaded, reference, "sif_v1")
