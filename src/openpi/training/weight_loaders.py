import dataclasses
import logging
import re
from typing import Protocol, runtime_checkable

import flax.traverse_util
import numpy as np

from openpi.models import sif_manifest
import openpi.models.model as _model
import openpi.shared.array_typing as at
import openpi.shared.download as download

logger = logging.getLogger(__name__)


@runtime_checkable
class WeightLoader(Protocol):
    def load(self, params: at.Params) -> at.Params:
        """Loads the model weights.

        Args:
            params: Parameters of the model. This is a nested structure of array-like objects that
                represent the model's parameters.

        Returns:
            Loaded parameters. The structure must be identical to `params`. If returning a subset of
            the parameters the loader must merge the loaded parameters with `params`.
        """


@dataclasses.dataclass(frozen=True)
class NoOpWeightLoader(WeightLoader):
    def load(self, params: at.Params) -> at.Params:
        return params


@dataclasses.dataclass(frozen=True)
class CheckpointWeightLoader(WeightLoader):
    """Loads an entire set of weights from a checkpoint.

    Compatible with:
      trained checkpoints:
        example: "./checkpoints/<config>/<exp>/<step>/params"
      released checkpoints:
        example: "gs://openpi-assets/checkpoints/<model>/params"
    """

    params_path: str
    # New adapter parameters are intentionally initialized by the target model
    # when loading a baseline checkpoint. Keep the default scoped to LoRA for
    # backward compatibility and opt into TORFA explicitly in its config.
    missing_regex: str = ".*lora.*"

    def load(self, params: at.Params) -> at.Params:
        # We are loading np.ndarray and relying on the training code to properly convert and shard the params.
        loaded_params = _model.restore_params(download.maybe_download(self.params_path), restore_type=np.ndarray)
        # Add all missing LoRA weights.
        return _merge_params(loaded_params, params, missing_regex=self.missing_regex)


@dataclasses.dataclass(frozen=True)
class SifV1CheckpointWeightLoader(WeightLoader):
    """Strict official-checkpoint loader for a preregistered SIF v1 arm."""

    params_path: str
    variant: sif_manifest.SifV1Variant

    def load(self, params: at.Params) -> at.Params:
        loaded_params = _model.restore_params(download.maybe_download(self.params_path), restore_type=np.ndarray)
        return merge_sif_v1_checkpoint_params(loaded_params, params, self.variant)


@dataclasses.dataclass(frozen=True)
class PaliGemmaWeightLoader(WeightLoader):
    """Loads weights from the official PaliGemma checkpoint.

    This will overwrite existing weights with similar names while keeping all extra weights intact.
    This allows us to support the action expert which is used by the Pi0 model.
    """

    def load(self, params: at.Params) -> at.Params:
        path = download.maybe_download(
            "gs://vertex-model-garden-paligemma-us/paligemma/pt_224.npz", gs={"token": "anon"}
        )
        with path.open("rb") as f:
            flat_params = dict(np.load(f, allow_pickle=False))
        loaded_params = {"PaliGemma": flax.traverse_util.unflatten_dict(flat_params, sep="/")["params"]}
        # Add all missing weights.
        return _merge_params(loaded_params, params, missing_regex=".*")


def _merge_params(loaded_params: at.Params, params: at.Params, *, missing_regex: str) -> at.Params:
    """Merges the loaded parameters with the reference parameters.

    Args:
        loaded_params: The parameters to merge.
        params: The reference parameters.
        missing_regex: A regex pattern for all missing keys that should be merged from the reference parameters.

    Returns:
        A new dictionary with the merged parameters.
    """
    flat_ref = flax.traverse_util.flatten_dict(params, sep="/")
    flat_loaded = flax.traverse_util.flatten_dict(loaded_params, sep="/")

    # First, take all weights that are a subset of the reference weights.
    result = {}
    for k, v in flat_loaded.items():
        if k in flat_ref:
            result[k] = v.astype(flat_ref[k].dtype) if v.dtype != flat_ref[k].dtype else v

    flat_loaded.clear()

    # Then, merge any missing weights as defined by the missing regex.
    pattern = re.compile(missing_regex)
    for k in {k for k in flat_ref if pattern.fullmatch(k)}:
        if k not in result:
            result[k] = flat_ref[k]

    return flax.traverse_util.unflatten_dict(result, sep="/")


def merge_sif_v1_checkpoint_params(
    loaded_params: at.Params,
    reference_params: at.Params,
    variant: sif_manifest.SifV1Variant,
) -> at.Params:
    """Require exact official coverage while preserving only declared adapter initialization."""
    adapter = sif_manifest.partition_adapter_params(reference_params, variant)
    declared_adapter_paths = {**adapter.common, **adapter.specific}
    flat_reference = flax.traverse_util.flatten_dict(reference_params, sep="/")
    flat_loaded = flax.traverse_util.flatten_dict(loaded_params, sep="/")

    extra = [path for path in sorted(flat_loaded) if path not in flat_reference or path in declared_adapter_paths]
    if extra:
        raise ValueError(f"SIF v1 official checkpoint has extra or adapter parameter leaves: {extra}")
    missing = [
        path for path in sorted(flat_reference) if path not in declared_adapter_paths and path not in flat_loaded
    ]
    if missing:
        raise ValueError(f"SIF v1 official checkpoint is missing non-adapter parameter leaves: {missing}")

    result: dict[str, object] = {}
    for path in sorted(flat_reference):
        reference = flat_reference[path]
        if path in declared_adapter_paths:
            result[path] = reference
            continue
        loaded = flat_loaded[path]
        if loaded.shape != reference.shape:
            raise ValueError(f"SIF v1 checkpoint shape mismatch at {path}: {loaded.shape} != {reference.shape}")
        result[path] = loaded.astype(reference.dtype) if loaded.dtype != reference.dtype else loaded
    return flax.traverse_util.unflatten_dict(result, sep="/")
