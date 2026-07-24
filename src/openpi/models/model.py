import abc
from collections.abc import Sequence
import dataclasses
import enum
import logging
import pathlib
from typing import Generic, TypeVar

import augmax
from flax import nnx
from flax import struct
from flax import traverse_util
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
import safetensors
import torch

from openpi.models_pytorch import pi0_pytorch
from openpi.shared import image_tools
import openpi.shared.array_typing as at

logger = logging.getLogger("openpi")

# Type variable for array types (JAX arrays, PyTorch tensors, or numpy arrays)
ArrayT = TypeVar("ArrayT", bound=jax.Array | torch.Tensor | np.ndarray)


class ModelType(enum.Enum):
    """Supported model types."""

    PI0 = "pi0"
    PI0_FAST = "pi0_fast"
    PI05 = "pi05"


# The model always expects these images
IMAGE_KEYS = (
    "base_0_rgb",
    "left_wrist_0_rgb",
    "right_wrist_0_rgb",
)


# This may need change if we release a small model.
IMAGE_RESOLUTION = (224, 224)


# Data format
#
# Data transforms produce the model input as a nested dictionary which is later converted
# into `Obesrvation` and `Actions` objects. See below.
#
# In the dictory form, this data should look like:
# {
#     # Observation data.
#     "image": {
#         "base_0_rgb": (float32|uint8)[*b, h, w, 3],  # RGB image in [-1, 1] or [0, 255]
#         ...  # Additional camera views
#     },
#     "image_mask": {
#         "base_0_rgb": bool[*b],  # True if image is valid
#         ...  # Masks for additional views
#     },
#     "state": float32[*b, s],  # Low-dimensional robot state
#     "tokenized_prompt": int32[*b, l],  # Optional, tokenized language prompt
#     "tokenized_prompt_mask": bool[*b, l],  # Optional, mask for tokenized prompt
#     "token_ar_mask": int32[*b, l],  # Optional, autoregressive mask for FAST model
#     "token_loss_mask": bool[*b, l],  # Optional, loss mask for FAST model
#
#      # Actions data.
#      "actions": float32[*b ah ad]
# }
# where:
#   *b = batch dimensions
#   h,w = image height/width
#   s = state dimension
#   l = sequence length
#
@at.typecheck
@struct.dataclass
class Observation(Generic[ArrayT]):
    """Holds observations, i.e., inputs to the model.

    See `Observation.from_dict` to see the expected dictionary form. This is the format
    that should be produced by the data transforms.
    """

    # Images, in [-1, 1] float32.
    images: dict[str, at.Float[ArrayT, "*b h w c"]]
    # Image masks, with same keys as images.
    image_masks: dict[str, at.Bool[ArrayT, "*b"]]
    # Low-dimensional robot state.
    state: at.Float[ArrayT, "*b s"]

    # Optional frozen proposal-Router sidecar inputs. These are inference-time
    # signals, never ground-truth object labels.
    por_visual_slots: ArrayT | None = None
    por_geometry: ArrayT | None = None
    por_router_probabilities: ArrayT | None = None
    por_phase_probabilities: ArrayT | None = None
    por_proposal_mask: ArrayT | None = None

    # Frozen causal ObjectProgressQuery outputs for unified pi0.5 conditioning.
    # The recurrent 256-d belief remains inside the progress engine and is not
    # part of the action-model boundary.
    progress_phase_probabilities: ArrayT | None = None
    progress_role_probabilities: ArrayT | None = None
    progress_visual_slots: ArrayT | None = None
    progress_geometry: ArrayT | None = None
    progress_slot_mask: ArrayT | None = None

    # Optional temporal object-relation supervision. These fields are absent on
    # the official baseline path and are consumed only by TORFA-enabled models.
    object_boxes: ArrayT | None = None
    object_masks: ArrayT | None = None
    object_ids: ArrayT | None = None
    object_relevance: ArrayT | None = None
    object_mask_valid: ArrayT | None = None
    segmentations: dict[str, ArrayT] | None = None
    segmentation_history: ArrayT | None = None
    image_history: dict[str, ArrayT] | None = None
    structural_domain_valid: ArrayT | None = None

    # Tokenized prompt.
    tokenized_prompt: at.Int[ArrayT, "*b l"] | None = None
    # Tokenized prompt mask.
    tokenized_prompt_mask: at.Bool[ArrayT, "*b l"] | None = None

    # pi0-fast model specific fields.

    # Token auto-regressive mask (for FAST autoregressive model).
    token_ar_mask: at.Int[ArrayT, "*b l"] | None = None
    # Token loss mask (for FAST autoregressive model).
    token_loss_mask: at.Bool[ArrayT, "*b l"] | None = None

    @classmethod
    def from_dict(cls, data: at.PyTree[ArrayT]) -> "Observation[ArrayT]":
        """This method defines the mapping between unstructured data (i.e., nested dict) to the structured Observation format."""
        # Ensure that tokenized_prompt and tokenized_prompt_mask are provided together.
        if ("tokenized_prompt" in data) != ("tokenized_prompt_mask" in data):
            raise ValueError("tokenized_prompt and tokenized_prompt_mask must be provided together.")
        # If images are uint8, convert them to [-1, 1] float32.
        for key in data["image"]:
            if data["image"][key].dtype == np.uint8:
                data["image"][key] = data["image"][key].astype(np.float32) / 255.0 * 2.0 - 1.0
            elif hasattr(data["image"][key], "dtype") and data["image"][key].dtype == torch.uint8:
                data["image"][key] = data["image"][key].to(torch.float32).permute(0, 3, 1, 2) / 255.0 * 2.0 - 1.0
        if data.get("image_history") is not None:
            for key, history in data["image_history"].items():
                if history.dtype == np.uint8:
                    data["image_history"][key] = history.astype(np.float32) / 255.0 * 2.0 - 1.0
        return cls(
            images=data["image"],
            image_masks=data["image_mask"],
            state=data["state"],
            por_visual_slots=data.get("por_visual_slots"),
            por_geometry=data.get("por_geometry"),
            por_router_probabilities=data.get("por_router_probabilities"),
            por_phase_probabilities=data.get("por_phase_probabilities"),
            por_proposal_mask=data.get("por_proposal_mask"),
            progress_phase_probabilities=data.get("progress_phase_probabilities"),
            progress_role_probabilities=data.get("progress_role_probabilities"),
            progress_visual_slots=data.get("progress_visual_slots"),
            progress_geometry=data.get("progress_geometry"),
            progress_slot_mask=data.get("progress_slot_mask"),
            object_boxes=data.get("object_boxes"),
            object_masks=data.get("object_masks"),
            object_ids=data.get("object_ids"),
            object_relevance=data.get("object_relevance"),
            object_mask_valid=data.get("object_mask_valid"),
            segmentations=data.get("segmentations"),
            segmentation_history=data.get("segmentation_history"),
            image_history=data.get("image_history"),
            structural_domain_valid=data.get("structural_domain_valid"),
            tokenized_prompt=data.get("tokenized_prompt"),
            tokenized_prompt_mask=data.get("tokenized_prompt_mask"),
            token_ar_mask=data.get("token_ar_mask"),
            token_loss_mask=data.get("token_loss_mask"),
        )

    def to_dict(self) -> at.PyTree[ArrayT]:
        """Convert the Observation to a nested dict."""
        result = dataclasses.asdict(self)
        result["image"] = result.pop("images")
        result["image_mask"] = result.pop("image_masks")
        return result


# Defines the format of the actions. This field is included as "actions" inside the dictionary
# produced by the data transforms.
Actions = at.Float[ArrayT, "*b ah ad"]


def preprocess_observation(
    rng: at.KeyArrayLike | None,
    observation: Observation,
    *,
    train: bool = False,
    image_keys: Sequence[str] = IMAGE_KEYS,
    image_resolution: tuple[int, int] = IMAGE_RESOLUTION,
) -> Observation:
    """Preprocess the observations by performing image augmentations (if train=True), resizing (if necessary), and
    filling in a default image mask (if necessary).
    """

    if not set(image_keys).issubset(observation.images):
        raise ValueError(f"images dict missing keys: expected {image_keys}, got {list(observation.images)}")

    batch_shape = observation.state.shape[:-1]

    out_images = {}
    for key in image_keys:
        image = observation.images[key]
        if image.shape[1:3] != image_resolution:
            logger.info(f"Resizing image {key} from {image.shape[1:3]} to {image_resolution}")
            image = image_tools.resize_with_pad(image, *image_resolution)

        if train:
            # Convert from [-1, 1] to [0, 1] for augmax.
            image = image / 2.0 + 0.5

            transforms = []
            if "wrist" not in key:
                height, width = image.shape[1:3]
                transforms += [
                    augmax.RandomCrop(int(width * 0.95), int(height * 0.95)),
                    augmax.Resize(width, height),
                    augmax.Rotate((-5, 5)),
                ]
            transforms += [
                augmax.ColorJitter(brightness=0.3, contrast=0.4, saturation=0.5),
            ]
            sub_rngs = jax.random.split(rng, image.shape[0])
            image = jax.vmap(augmax.Chain(*transforms))(sub_rngs, image)

            # Back to [-1, 1].
            image = image * 2.0 - 1.0

        out_images[key] = image

    out_history = None
    if observation.image_history is not None:
        out_history = {}
        for key, history in observation.image_history.items():
            if key not in image_keys:
                continue
            # History is [batch, frames, height, width, channels]. Resize each
            # frame with the same deterministic pad operation as current views.
            batch, frames = history.shape[:2]
            flat_history = history.reshape((batch * frames, *history.shape[2:]))
            if flat_history.shape[1:3] != image_resolution:
                flat_history = image_tools.resize_with_pad(flat_history, *image_resolution)
            out_history[key] = flat_history.reshape((batch, frames, *flat_history.shape[1:]))

    out_segmentation_history = None
    if observation.segmentation_history is not None:
        out_segmentation_history = jnp.asarray(observation.segmentation_history)

    # obtain mask
    out_masks = {}
    for key in out_images:
        if key not in observation.image_masks:
            # do not mask by default
            out_masks[key] = jnp.ones(batch_shape, dtype=jnp.bool)
        else:
            out_masks[key] = jnp.asarray(observation.image_masks[key])

    return Observation(
        images=out_images,
        image_masks=out_masks,
        state=observation.state,
        por_visual_slots=observation.por_visual_slots,
        por_geometry=observation.por_geometry,
        por_router_probabilities=observation.por_router_probabilities,
        por_phase_probabilities=observation.por_phase_probabilities,
        por_proposal_mask=observation.por_proposal_mask,
        progress_phase_probabilities=observation.progress_phase_probabilities,
        progress_role_probabilities=observation.progress_role_probabilities,
        progress_visual_slots=observation.progress_visual_slots,
        progress_geometry=observation.progress_geometry,
        progress_slot_mask=observation.progress_slot_mask,
        object_boxes=observation.object_boxes,
        object_masks=observation.object_masks,
        object_ids=observation.object_ids,
        object_relevance=observation.object_relevance,
        object_mask_valid=observation.object_mask_valid,
        segmentations=observation.segmentations,
        segmentation_history=out_segmentation_history,
        image_history=out_history,
        structural_domain_valid=observation.structural_domain_valid,
        tokenized_prompt=observation.tokenized_prompt,
        tokenized_prompt_mask=observation.tokenized_prompt_mask,
        token_ar_mask=observation.token_ar_mask,
        token_loss_mask=observation.token_loss_mask,
    )


def _merge_missing_optional_adapter_params(reference: at.Params, params: at.Params) -> at.Params:
    """Restore only newly added optional-adapter leaves from initialization.

    Checkpoints written before TORFA or POR parameters were introduced remain
    valid; every unrelated missing or mismatched leaf still fails the normal tree
    equality check in ``BaseModelConfig.load``.
    """
    flat_reference = traverse_util.flatten_dict(reference, sep="/")
    flat_params = traverse_util.flatten_dict(params, sep="/")
    prefixes = (
        "torfa/",
        "por_adapter/",
        "phase_only_adapter/",
        "phase_moe_adapter/",
        "phase_guarded_adapter/",
        "phase_token_adapter/",
        "object_progress_conditioner/",
    )
    missing_adapter = {key for key in flat_reference.keys() - flat_params.keys() if key.startswith(prefixes)}
    if missing_adapter:
        flat_params.update({key: flat_reference[key] for key in missing_adapter})
    return traverse_util.unflatten_dict(flat_params, sep="/")


def _has_missing_optional_adapter_params(reference: at.Params, params: at.Params) -> bool:
    flat_reference = traverse_util.flatten_dict(reference, sep="/")
    flat_params = traverse_util.flatten_dict(params, sep="/")
    prefixes = (
        "torfa/",
        "por_adapter/",
        "phase_only_adapter/",
        "phase_moe_adapter/",
        "phase_guarded_adapter/",
        "phase_token_adapter/",
        "object_progress_conditioner/",
    )
    return any(key.startswith(prefixes) for key in flat_reference.keys() - flat_params.keys())


def _merge_missing_torfa_params(reference: at.Params, params: at.Params) -> at.Params:
    """Backward-compatible name for pre-POR checkpoint tests and callers."""
    flat_reference = traverse_util.flatten_dict(reference, sep="/")
    flat_params = traverse_util.flatten_dict(params, sep="/")
    missing_torfa = {key for key in flat_reference.keys() - flat_params.keys() if key.startswith("torfa/")}
    flat_params.update({key: flat_reference[key] for key in missing_torfa})
    return traverse_util.unflatten_dict(flat_params, sep="/")


def _has_missing_torfa_params(reference: at.Params, params: at.Params) -> bool:
    """Backward-compatible name for pre-POR checkpoint tests and callers."""
    flat_reference = traverse_util.flatten_dict(reference, sep="/")
    flat_params = traverse_util.flatten_dict(params, sep="/")
    return any(key.startswith("torfa/") for key in flat_reference.keys() - flat_params.keys())


@dataclasses.dataclass(frozen=True)
class BaseModelConfig(abc.ABC):
    """Configuration shared by all models. Specific models should inherit from this class, and implement the `create`
    method to create the corresponding model.
    """

    # Action space dimension.
    action_dim: int
    # Action sequence length.
    action_horizon: int
    # Tokenized prompt maximum length.
    max_token_len: int

    @property
    @abc.abstractmethod
    def model_type(self) -> ModelType:
        """The model type."""

    @abc.abstractmethod
    def create(self, rng: at.KeyArrayLike) -> "BaseModel":
        """Create a new model, initializing parameters."""

    def load(
        self,
        params: at.Params,
        *,
        remove_extra_params: bool = True,
        allow_missing_optional_adapter_params: bool = False,
    ) -> "BaseModel":
        """Create a model with the given parameters.

        Missing optional adapter leaves are only bootstrapped when the caller
        explicitly opts in. This prevents a base checkpoint from silently
        becoming a random adapter model at inference or training time.
        """
        model = nnx.eval_shape(self.create, jax.random.key(0))
        graphdef, state = nnx.split(model)
        reference_params = state.to_pure_dict()
        if remove_extra_params:
            params = ocp.transform_utils.intersect_trees(reference_params, params)
        if _has_missing_optional_adapter_params(reference_params, params):
            if not allow_missing_optional_adapter_params:
                raise ValueError(
                    "Checkpoint is missing optional adapter parameters; pass "
                    "allow_missing_optional_adapter_params=True for an explicit zero-init bootstrap"
                )
            # ``eval_shape`` supplies the tree contract but not values. Only
            # materialize a concrete model when a newly added TORFA leaf is
            # absent; ordinary checkpoint loads retain the memory-efficient
            # abstract initialization path.
            initialized_model = self.create(jax.random.key(0))
            _, initialized_state = nnx.split(initialized_model)
            params = _merge_missing_optional_adapter_params(initialized_state.to_pure_dict(), params)
        at.check_pytree_equality(expected=reference_params, got=params, check_shapes=True, check_dtypes=False)
        state.replace_by_pure_dict(params)
        return nnx.merge(graphdef, state)

    def load_pytorch(self, train_config, weight_path: str):
        logger.info(f"train_config: {train_config}")
        model = pi0_pytorch.PI0Pytorch(config=train_config.model)
        safetensors.torch.load_model(model, weight_path)
        return model

    @abc.abstractmethod
    def inputs_spec(self, *, batch_size: int = 1) -> tuple[Observation, Actions]:
        """Returns the input specification for the model. Values are jax.ShapeDtypeStruct."""

    def fake_obs(self, batch_size: int = 1) -> Observation:
        observation_spec, _ = self.inputs_spec(batch_size=batch_size)
        return jax.tree.map(lambda x: jnp.ones(x.shape, x.dtype), observation_spec)

    def fake_act(self, batch_size: int = 1) -> Actions:
        _, action_spec = self.inputs_spec(batch_size=batch_size)
        return jax.tree.map(lambda x: jnp.ones(x.shape, x.dtype), action_spec)


@dataclasses.dataclass
class BaseModel(nnx.Module, abc.ABC):
    """Base class for all model implementations. Specific models should inherit from this class. They should call
    super().__init__() to initialize the shared attributes (action_dim, action_horizon, and max_token_len).
    """

    action_dim: int
    action_horizon: int
    max_token_len: int

    @abc.abstractmethod
    def compute_loss(
        self,
        rng: at.KeyArrayLike,
        observation: Observation,
        actions: Actions,
        *,
        train: bool = False,
    ) -> at.Float[at.Array, "*b ah"]: ...

    @abc.abstractmethod
    def sample_actions(self, rng: at.KeyArrayLike, observation: Observation, **kwargs) -> Actions: ...


def restore_params(
    params_path: pathlib.Path | str,
    *,
    restore_type: type[np.ndarray] | type[jax.Array] = jax.Array,
    dtype: jnp.dtype | None = None,
    sharding: jax.sharding.Sharding | None = None,
) -> at.Params:
    """Restores unstructured params PyTree from a checkpoint.

    This works with checkpoints saved with `save_state` during openpi training (see `training/checkpoints.py`) as
    well as pre-trained checkpoints released for openpi.

    Args:
        params_path: The local path to the checkpoint directory.
        restore_type: The type to restore the params as. Can be set to `np.ndarray` to load the params as a numpy array.
        dtype: The dtype to restore all params as. If not provided, will use the original dtype from the checkpoint.
        sharding: The sharding to use for the params. If not provided, the params will be replicated across all devices.

    Returns:
        The restored params.
    """
    params_path = pathlib.Path(params_path).resolve() if not str(params_path).startswith("gs://") else params_path

    if restore_type is jax.Array and sharding is None:
        mesh = jax.sharding.Mesh(jax.devices(), ("x",))
        sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    with ocp.PyTreeCheckpointer() as ckptr:
        metadata = ckptr.metadata(params_path)
        item = {"params": metadata["params"]}

        params = ckptr.restore(
            params_path,
            ocp.args.PyTreeRestore(
                item=item,
                restore_args=jax.tree.map(
                    lambda _: ocp.ArrayRestoreArgs(sharding=sharding, restore_type=restore_type, dtype=dtype), item
                ),
            ),
        )["params"]

    # If the params were saved with `save_state` during openpi training, every key path will end with "value", which is
    # added by `nnx.State`. We remove the "value" suffix here and always return what NNX calls a "pure dict".
    flat_params = traverse_util.flatten_dict(params)
    if all(kp[-1] == "value" for kp in flat_params):
        flat_params = {kp[:-1]: v for kp, v in flat_params.items()}
    return traverse_util.unflatten_dict(flat_params)
