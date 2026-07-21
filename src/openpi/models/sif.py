"""Structured Instance Field adapter and structural objective for pi0.5."""

from __future__ import annotations

import math

from flax import struct
import flax.nnx as nnx
import jax
import jax.numpy as jnp

from openpi.models import torfa as _torfa
from openpi.models.hungarian import match_padded

FIELD_SIDE = 16
NUM_FIELD_CHANNELS = 17
IDENTITY_DIM = 256


@struct.dataclass
class SifOutput:
    structured: jax.Array
    raw_residual: jax.Array
    residual: jax.Array
    residual_gate: jax.Array
    raw_residual_rms: jax.Array
    effective_residual_rms: jax.Array
    base_token_rms: jax.Array
    slots: jax.Array
    perception_slots: jax.Array
    temporal_slots: jax.Array
    field: jax.Array
    log_field: jax.Array
    field_pools: jax.Array
    presence: jax.Array
    log_absence: jax.Array
    identity_embeddings: jax.Array
    relation_attention: jax.Array
    boxes: jax.Array
    relevance_logits: jax.Array
    active_indices: jax.Array

    @property
    def slot_attention(self) -> jax.Array:
        object_field = jnp.moveaxis(self.field[..., 1:], -1, -3)
        return object_field.reshape((*object_field.shape[:4], -1))


class IdentityProjection(nnx.Module):
    def __init__(self, embedding_dim: int, *, rngs: nnx.Rngs):
        self.hidden = nnx.Linear(embedding_dim + 16, IDENTITY_DIM, rngs=rngs)
        self.output = nnx.Linear(IDENTITY_DIM, IDENTITY_DIM, rngs=rngs)

    def __call__(self, values: jax.Array) -> jax.Array:
        projected = self.output(jax.nn.gelu(self.hidden(values.astype(jnp.float32))))
        return projected / jnp.linalg.norm(projected, axis=-1, keepdims=True)


def stable_noisy_or(probabilities: jax.Array, *, axis: int | tuple[int, ...]) -> jax.Array:
    probabilities = probabilities.astype(jnp.float32)
    return -jnp.expm1(jnp.sum(jnp.log1p(-probabilities), axis=axis))


def categorical_object_log_absence(
    background_logits: jax.Array,
    object_logits: jax.Array,
    *,
    num_views: int,
) -> jax.Array:
    """Compute log P(object absent) without materializing saturated probabilities."""
    logits = jnp.concatenate([background_logits[:, None], object_logits], axis=1).astype(jnp.float32)
    num_objects = object_logits.shape[1]
    channels = jnp.arange(num_objects + 1)
    object_channels = jnp.arange(1, num_objects + 1)
    other_channels = channels[None, :] != object_channels[:, None]
    other_log_normalizer = jax.nn.logsumexp(
        jnp.where(other_channels[None, :, :, None], logits[:, None, :, :], -jnp.inf),
        axis=2,
    )
    object_log_odds = object_logits.astype(jnp.float32) - other_log_normalizer
    pixel_log_absence = -jax.nn.softplus(object_log_odds)
    tokens_per_view = object_logits.shape[-1] // num_views
    return pixel_log_absence.reshape((-1, num_objects, num_views, tokens_per_view)).transpose(0, 2, 1, 3).sum(-1)


def bernoulli_nll_from_log_absence(log_absence: jax.Array, present: jax.Array) -> jax.Array:
    """Bernoulli NLL parameterized by a finite noisy-OR log-absence probability."""
    log_absence = log_absence.astype(jnp.float32)
    present = present.astype(jnp.bool_)
    positive_input = jnp.where(present, log_absence, -1.0)
    negative_input = jnp.where(present, -1.0, log_absence)
    positive_nll = -jnp.log(-jnp.expm1(positive_input))
    negative_nll = -negative_input
    return jnp.where(present, positive_nll, negative_nll)


def _exclusive_log_survival(log_absence: jax.Array, *, reverse: bool) -> jax.Array:
    log_survival = jnp.flip(log_absence, axis=-1) if reverse else log_absence
    exclusive = jnp.concatenate(
        [jnp.zeros_like(log_survival[..., :1]), jnp.cumsum(log_survival[..., :-1], axis=-1)],
        axis=-1,
    )
    return jnp.flip(exclusive, axis=-1) if reverse else exclusive


def _log_noisy_or(log_presence: jax.Array, log_absence: jax.Array, *, axis: int) -> jax.Array:
    log_presence = jnp.moveaxis(log_presence, axis, -1)
    log_absence = jnp.moveaxis(log_absence, axis, -1)
    first_event = log_presence + _exclusive_log_survival(log_absence, reverse=False)
    return jax.nn.logsumexp(first_event, axis=-1)


def _conditional_boundaries(
    axis_log_presence: jax.Array,
    axis_log_absence: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    first_log_mass = axis_log_presence + _exclusive_log_survival(axis_log_absence, reverse=False)
    last_log_mass = axis_log_presence + _exclusive_log_survival(axis_log_absence, reverse=True)
    first_mass = jnp.exp(first_log_mass - jax.nn.logsumexp(first_log_mass, axis=-1, keepdims=True))
    last_mass = jnp.exp(last_log_mass - jax.nn.logsumexp(last_log_mass, axis=-1, keepdims=True))
    size = axis_log_presence.shape[-1]
    left_edges = jnp.arange(size, dtype=jnp.float32) / size
    right_edges = (jnp.arange(size, dtype=jnp.float32) + 1.0) / size
    first = jnp.sum(first_mass * left_edges, axis=-1)
    last = jnp.sum(last_mass * right_edges, axis=-1)
    return first, last


def field_to_tight_box(object_log_field: jax.Array, object_log_complement: jax.Array) -> jax.Array:
    object_log_field = object_log_field.astype(jnp.float32)
    object_log_complement = object_log_complement.astype(jnp.float32)
    if object_log_field.shape[-2:] != (FIELD_SIDE, FIELD_SIDE):
        raise ValueError(f"SIF object field must end in {(FIELD_SIDE, FIELD_SIDE)}, got {object_log_field.shape}")
    column_log_presence = _log_noisy_or(object_log_field, object_log_complement, axis=-2)
    row_log_presence = _log_noisy_or(object_log_field, object_log_complement, axis=-1)
    column_log_absence = jnp.sum(object_log_complement, axis=-2)
    row_log_absence = jnp.sum(object_log_complement, axis=-1)
    left, right = _conditional_boundaries(column_log_presence, column_log_absence)
    top, bottom = _conditional_boundaries(row_log_presence, row_log_absence)
    return jnp.stack([left, top, right - left, bottom - top], axis=-1)


def mass_normalized_field_pool(object_log_field: jax.Array, values: jax.Array) -> jax.Array:
    """Pool two-view patch features from ``[B,V,K,P]`` and ``[B,V,P,D]``."""
    object_log_field = object_log_field.astype(jnp.float32)
    values = values.astype(jnp.float32)
    normalized_log_field = object_log_field - jax.nn.logsumexp(
        object_log_field,
        axis=(1, 3),
        keepdims=True,
    )
    return jnp.einsum("bvkp,bvpd->bkd", jnp.exp(normalized_log_field), values)


def categorical_object_log_complement(channel_first_log_field: jax.Array) -> jax.Array:
    """Return log(1 - p_k) for every object channel from finite categorical log-probabilities."""
    num_channels = channel_first_log_field.shape[-3]
    channels = jnp.arange(num_channels)
    object_channels = jnp.arange(1, num_channels)
    other_channels = channels[None, :] != object_channels[:, None]
    expanded = channel_first_log_field[..., None, :, :, :]
    return jax.nn.logsumexp(
        jnp.where(other_channels[..., None, None], expanded, -jnp.inf),
        axis=-3,
    )


def _xywh_to_xyxy(boxes: jax.Array) -> jax.Array:
    return jnp.concatenate([boxes[..., :2], boxes[..., :2] + boxes[..., 2:]], axis=-1)


def _pairwise_generalized_iou(predicted: jax.Array, targets: jax.Array) -> jax.Array:
    predicted_xyxy = _xywh_to_xyxy(predicted)[..., :, None, :]
    target_xyxy = _xywh_to_xyxy(targets)[..., None, :, :]
    intersection_min = jnp.maximum(predicted_xyxy[..., :2], target_xyxy[..., :2])
    intersection_max = jnp.minimum(predicted_xyxy[..., 2:], target_xyxy[..., 2:])
    intersection = jnp.prod(jnp.maximum(intersection_max - intersection_min, 0.0), axis=-1)
    predicted_area = jnp.prod(predicted_xyxy[..., 2:] - predicted_xyxy[..., :2], axis=-1)
    target_area = jnp.prod(target_xyxy[..., 2:] - target_xyxy[..., :2], axis=-1)
    union = predicted_area + target_area - intersection
    iou = intersection / union
    enclosing_min = jnp.minimum(predicted_xyxy[..., :2], target_xyxy[..., :2])
    enclosing_max = jnp.maximum(predicted_xyxy[..., 2:], target_xyxy[..., 2:])
    enclosing = jnp.prod(enclosing_max - enclosing_min, axis=-1)
    return iou - (enclosing - union) / enclosing


def _aligned_generalized_iou(predicted: jax.Array, targets: jax.Array) -> jax.Array:
    return jnp.diagonal(_pairwise_generalized_iou(predicted, targets), axis1=-2, axis2=-1)


def _relative_geometry(left: jax.Array, right: jax.Array) -> jax.Array:
    left_center = left[..., :2] + 0.5 * left[..., 2:]
    right_center = right[..., :2] + 0.5 * right[..., 2:]
    delta = right_center - left_center
    log_scale = jnp.log(right[..., 2:] / left[..., 2:])
    left_xyxy = _xywh_to_xyxy(left)
    right_xyxy = _xywh_to_xyxy(right)
    intersection = jnp.prod(
        jnp.maximum(
            jnp.minimum(left_xyxy[..., 2:], right_xyxy[..., 2:]) - jnp.maximum(left_xyxy[..., :2], right_xyxy[..., :2]),
            0.0,
        ),
        axis=-1,
    )
    union = jnp.prod(left[..., 2:], axis=-1) + jnp.prod(right[..., 2:], axis=-1) - intersection
    iou = intersection / union
    distance = jnp.linalg.norm(delta, axis=-1)
    return jnp.concatenate([delta, log_scale, iou[..., None], distance[..., None]], axis=-1)


def _resize_field(values: jax.Array, field_side: int = FIELD_SIDE) -> jax.Array:
    values = values.astype(jnp.float32)
    return jax.image.resize(
        values,
        (*values.shape[:-2], field_side, field_side),
        method="linear",
        antialias=True,
    )


def _missing_mask_box_union(
    object_boxes: jax.Array,
    object_masks: jax.Array,
    object_mask_valid: jax.Array,
    image_shape: tuple[int, int],
) -> jax.Array:
    height, width = image_shape
    x = (jnp.arange(width, dtype=jnp.float32) + 0.5) / width
    y = (jnp.arange(height, dtype=jnp.float32) + 0.5) / height
    grid_x, grid_y = jnp.meshgrid(x, y)
    left = object_boxes[..., 0, None, None]
    top = object_boxes[..., 1, None, None]
    right = left + object_boxes[..., 2, None, None]
    bottom = top + object_boxes[..., 3, None, None]
    inside = (grid_x >= left) & (grid_x < right) & (grid_y >= top) & (grid_y < bottom)
    missing = object_masks & ~object_mask_valid
    return jnp.any(inside & missing[..., None, None], axis=3)


def build_pairwise_field_targets(
    segmentation_history: jax.Array,
    object_boxes: jax.Array,
    object_masks: jax.Array,
    object_ids: jax.Array,
    object_mask_valid: jax.Array,
    structural_domain_valid: jax.Array,
    *,
    field_side: int = FIELD_SIDE,
) -> tuple[jax.Array, jax.Array]:
    """Build target-specific foreground and continuous known weights before matching."""
    segmentation = jnp.asarray(segmentation_history)
    boxes = jnp.asarray(object_boxes, dtype=jnp.float32)
    visible = jnp.asarray(object_masks, dtype=jnp.bool_)
    ids = jnp.asarray(object_ids, dtype=jnp.int32)
    mask_valid = jnp.asarray(object_mask_valid, dtype=jnp.bool_)
    domain_valid = jnp.asarray(structural_domain_valid, dtype=jnp.bool_)
    missing_union = _missing_mask_box_union(boxes, visible, mask_valid, segmentation.shape[-2:])

    same_id = (segmentation[..., None, :, :] == ids[..., :, None, None]) & visible[..., :, None, None]
    same_id &= ids[..., :, None, None] > 0
    zero_negative = (segmentation == 0) & ~missing_union
    known = domain_valid[..., None, None, None] & (same_id | zero_negative[..., None, :, :])
    target_exists = jnp.any(visible & domain_valid[..., None], axis=(1, 2))
    known &= target_exists[:, None, None, :, None, None]
    numerator = _resize_field((same_id & known).astype(jnp.float32), field_side)
    weight = _resize_field(known.astype(jnp.float32), field_side)
    target = numerator / jnp.where(weight > 0.0, weight, 1.0)
    return target, weight


def build_categorical_field_targets(
    segmentation_history: jax.Array,
    object_boxes: jax.Array,
    object_masks: jax.Array,
    object_ids: jax.Array,
    object_mask_valid: jax.Array,
    structural_domain_valid: jax.Array,
    target_indices: jax.Array,
    matched_valid: jax.Array,
    *,
    field_side: int = FIELD_SIDE,
) -> tuple[jax.Array, jax.Array]:
    segmentation = jnp.asarray(segmentation_history)
    boxes = jnp.asarray(object_boxes, dtype=jnp.float32)
    visible = jnp.asarray(object_masks, dtype=jnp.bool_)
    ids = jnp.asarray(object_ids, dtype=jnp.int32)
    mask_valid = jnp.asarray(object_mask_valid, dtype=jnp.bool_)
    domain_valid = jnp.asarray(structural_domain_valid, dtype=jnp.bool_)
    missing_union = _missing_mask_box_union(boxes, visible, mask_valid, segmentation.shape[-2:])

    gather_indices = jnp.broadcast_to(target_indices[:, None, None, :], (*ids.shape[:3], target_indices.shape[-1]))
    matched_ids = jnp.take_along_axis(ids, gather_indices, axis=3)
    matched_visible = jnp.take_along_axis(visible, gather_indices, axis=3)
    matched_visible &= matched_valid[:, None, None, :]
    object_channels = segmentation[..., None, :, :] == matched_ids[..., :, None, None]
    object_channels &= matched_visible[..., :, None, None] & (matched_ids[..., :, None, None] > 0)
    background = (segmentation == 0) & ~missing_union
    known = domain_valid[..., None, None] & (background | jnp.any(object_channels, axis=3))
    one_hot = jnp.concatenate([background[..., None, :, :], object_channels], axis=3)
    numerator = _resize_field((one_hot & known[..., None, :, :]).astype(jnp.float32), field_side)
    weight = _resize_field(known.astype(jnp.float32), field_side)
    target = numerator / jnp.where(weight[..., None, :, :] > 0.0, weight[..., None, :, :], 1.0)
    return target, weight


def sif_pair_cost(
    predicted_boxes: jax.Array,
    predicted_log_fields: jax.Array,
    predicted_log_complements: jax.Array,
    target_boxes: jax.Array,
    target_box_valid: jax.Array,
    target_fields: jax.Array,
    target_field_weight: jax.Array,
    target_nonpadding: jax.Array,
) -> jax.Array:
    """Availability-normalized SIF matching cost over frame/view axes."""
    predicted_boxes = predicted_boxes.astype(jnp.float32)
    predicted_log_fields = predicted_log_fields.astype(jnp.float32)
    predicted_log_complements = predicted_log_complements.astype(jnp.float32)
    target_boxes = target_boxes.astype(jnp.float32)
    target_box_valid = target_box_valid.astype(jnp.bool_)
    target_fields = target_fields.astype(jnp.float32)
    target_field_weight = target_field_weight.astype(jnp.float32)
    target_nonpadding = target_nonpadding.astype(jnp.bool_)

    valid_box_count = jnp.sum(target_box_valid.astype(jnp.float32), axis=(1, 2))
    l1_values = jnp.abs(predicted_boxes[..., :, None, :] - target_boxes[..., None, :, :])
    l1_sum = jnp.sum(l1_values * target_box_valid[..., None, :, None], axis=(1, 2, 5))
    l1_available = valid_box_count > 0
    l1_mean = l1_sum / jnp.where(l1_available[:, None, :], 4.0 * valid_box_count[:, None, :], 1.0)

    unit_box = jnp.asarray([0.0, 0.0, 1.0, 1.0], dtype=jnp.float32)
    giou_valid = target_box_valid & jnp.all(target_boxes[..., 2:] > 0.0, axis=-1)
    valid_giou_count = jnp.sum(giou_valid.astype(jnp.float32), axis=(1, 2))
    valid_target_boxes = jnp.where(giou_valid[..., None], target_boxes, unit_box)
    giou = _pairwise_generalized_iou(predicted_boxes, valid_target_boxes)
    giou_sum = jnp.sum(giou * giou_valid[..., None, :], axis=(1, 2))
    giou_available = valid_giou_count > 0
    giou_mean = giou_sum / jnp.where(giou_available[:, None, :], valid_giou_count[:, None, :], 1.0)

    field_weight = target_field_weight * target_nonpadding[:, None, None, :, None, None]
    log_probability = predicted_log_fields[..., :, None, :, :]
    log_complement = predicted_log_complements[..., :, None, :, :]
    probability = jnp.exp(log_probability)
    target = target_fields[..., None, :, :, :]
    weight = field_weight[..., None, :, :, :]
    bce = -target * log_probability - (1.0 - target) * log_complement
    weight_sum = jnp.sum(field_weight, axis=(1, 2, 4, 5))
    bce_available = weight_sum > 0.0
    bce_mean = jnp.sum(bce * weight, axis=(1, 2, 5, 6)) / jnp.where(
        bce_available[:, None, :], weight_sum[:, None, :], 1.0
    )

    intersection = jnp.sum(probability * target * weight, axis=(1, 2, 5, 6))
    predicted_mass = jnp.sum(probability * weight, axis=(1, 2, 5, 6))
    target_mass = jnp.sum(target * weight, axis=(1, 2, 5, 6))
    dice = (2.0 * intersection + 1.0) / (predicted_mass + target_mass + 1.0)
    dice_available = target_mass[:, 0, :] > 0.0

    denominator = (
        5.0 * l1_available[:, None, :]
        + 2.0 * giou_available[:, None, :]
        + bce_available[:, None, :]
        + dice_available[:, None, :]
    )
    numerator = (
        5.0 * l1_available[:, None, :] * l1_mean
        + 2.0 * giou_available[:, None, :] * (1.0 - giou_mean)
        + bce_available[:, None, :] * bce_mean
        + dice_available[:, None, :] * (1.0 - dice)
    )
    denominator = jnp.where(target_nonpadding[:, None, :], denominator, 1.0)
    return jnp.where(target_nonpadding[:, None, :], 9.0 * numerator / denominator, 0.0)


def frame_restricted_sif_pair_cost(
    predicted_boxes: jax.Array,
    predicted_log_fields: jax.Array,
    predicted_log_complements: jax.Array,
    target_boxes: jax.Array,
    target_box_valid: jax.Array,
    target_fields: jax.Array,
    target_field_weight: jax.Array,
    target_nonpadding: jax.Array,
) -> jax.Array:
    """Apply the frozen SIF pair cost independently to every window frame."""
    batch_size, num_frames = predicted_boxes.shape[:2]

    def flatten_frames(values: jax.Array) -> jax.Array:
        return values.reshape((batch_size * num_frames, 1, *values.shape[2:]))

    costs = sif_pair_cost(
        flatten_frames(predicted_boxes),
        flatten_frames(predicted_log_fields),
        flatten_frames(predicted_log_complements),
        flatten_frames(target_boxes),
        flatten_frames(target_box_valid),
        flatten_frames(target_fields),
        flatten_frames(target_field_weight),
        target_nonpadding.reshape((batch_size * num_frames, target_nonpadding.shape[-1])),
    )
    return costs.reshape((batch_size, num_frames, *costs.shape[1:]))


def assigned_categorical_field_dice(
    object_field: jax.Array,
    categorical_target: jax.Array,
    categorical_weight: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Compute assigned object Dice on the categorical CE's shared known domain."""
    assigned_object_target = categorical_target[..., 1:, :, :]
    weight = categorical_weight[..., None, :, :]
    intersection = jnp.sum(object_field * assigned_object_target * weight, axis=(-2, -1))
    predicted_mass = jnp.sum(object_field * weight, axis=(-2, -1))
    target_mass = jnp.sum(assigned_object_target * weight, axis=(-2, -1))
    dice = (2.0 * intersection + 1.0) / (predicted_mass + target_mass + 1.0)
    return dice, target_mass


def _gather_targets(values: jax.Array, target_indices: jax.Array) -> jax.Array:
    batch, frames, views, _, *tail = values.shape
    predictions = target_indices.shape[-1]
    indices = jnp.broadcast_to(
        target_indices[:, None, None, :, *([None] * len(tail))],
        (batch, frames, views, predictions, *tail),
    )
    return jnp.take_along_axis(values, indices, axis=3)


def _arrange_assignments(
    costs: jax.Array,
    target_nonpadding: jax.Array,
    num_predictions: int,
) -> tuple[jax.Array, jax.Array]:
    rows, columns, pair_valid = jax.vmap(match_padded)(costs, target_nonpadding)
    target_indices, matched_valid = jax.vmap(
        lambda r, c, v: _torfa._arrange_assignment(r, c, v, num_predictions)  # noqa: SLF001
    )(rows, columns, pair_valid)
    return jax.lax.stop_gradient(target_indices), jax.lax.stop_gradient(matched_valid)


def _directional_identity_info_nce(
    embeddings: jax.Array,
    object_ids: jax.Array,
    valid: jax.Array,
    temperature: float,
    source: int,
    destination: int,
) -> jax.Array:
    embeddings = embeddings.astype(jnp.float32)
    batch_size, _, num_slots, feature_dim = embeddings.shape
    batch_ids = jnp.repeat(jnp.arange(batch_size), num_slots)
    anchors = embeddings[:, source].reshape((-1, feature_dim))
    candidates = embeddings[:, destination].reshape((-1, feature_dim))
    anchor_ids = object_ids[:, source].reshape((-1,))
    candidate_ids = object_ids[:, destination].reshape((-1,))
    anchor_valid = valid[:, source].reshape((-1,))
    candidate_valid = valid[:, destination].reshape((-1,))
    logits = jnp.einsum("ad,cd->ac", anchors, candidates) / temperature
    positives = (
        (anchor_ids[:, None] == candidate_ids[None, :])
        & (batch_ids[:, None] == batch_ids[None, :])
        & anchor_valid[:, None]
        & candidate_valid[None, :]
    )
    log_denominator = jax.nn.logsumexp(jnp.where(candidate_valid[None, :], logits, -jnp.inf), axis=-1)
    log_numerator = jax.nn.logsumexp(jnp.where(positives, logits, -jnp.inf), axis=-1)
    eligible = anchor_valid & jnp.any(positives, axis=-1)
    return jnp.sum(jnp.where(eligible, log_denominator - log_numerator, 0.0)) / jnp.sum(eligible)


def _identity_info_nce(
    embeddings: jax.Array,
    object_ids: jax.Array,
    valid: jax.Array,
    temperature: float,
) -> jax.Array:
    directions = (
        _directional_identity_info_nce(embeddings, object_ids, valid, temperature, 0, 1),
        _directional_identity_info_nce(embeddings, object_ids, valid, temperature, 1, 0),
        _directional_identity_info_nce(embeddings, object_ids, valid, temperature, 1, 2),
        _directional_identity_info_nce(embeddings, object_ids, valid, temperature, 2, 1),
    )
    return jnp.mean(jnp.stack(directions))


def _active_scores(presence: jax.Array, relevance_logits: jax.Array) -> jax.Array:
    evidence = presence.astype(jnp.float32) * jax.nn.sigmoid(relevance_logits.astype(jnp.float32))
    return 1.0 - jnp.prod(1.0 - evidence, axis=(1, 2))


def _aggregate_pair_geometry(
    boxes: jax.Array,
    presence: jax.Array,
    active_indices: jax.Array,
    pair_indices: jax.Array,
) -> jax.Array:
    batch_size, num_frames, num_views, _, _ = boxes.shape
    num_active = active_indices.shape[-1]
    box_indices = jnp.broadcast_to(
        active_indices[:, None, None, :, None],
        (batch_size, num_frames, num_views, num_active, 4),
    )
    active_boxes = jnp.take_along_axis(boxes, box_indices, axis=3)
    presence_indices = jnp.broadcast_to(
        active_indices[:, None, None],
        (batch_size, num_frames, num_views, num_active),
    )
    active_presence = jnp.take_along_axis(presence, presence_indices, axis=3)
    left, right = pair_indices[:, 0], pair_indices[:, 1]
    geometry = _relative_geometry(active_boxes[..., left, :], active_boxes[..., right, :])
    recency = (jnp.arange(num_frames, dtype=jnp.float32) + 1.0) / num_frames
    weights = active_presence[..., left] * active_presence[..., right] * recency[None, :, None, None]
    return jnp.sum(geometry * weights[..., None], axis=(1, 2)) / jnp.sum(weights, axis=(1, 2))[..., None]


class SifPrefix(_torfa.TorfaPrefix):
    """TORFA common path with a categorical Structured Instance Field."""

    def __init__(
        self,
        embedding_dim: int,
        *,
        num_perception_slots: int = 16,
        num_action_slots: int = 8,
        num_relations: int = 8,
        num_views: int = 2,
        slot_iterations: int = 3,
        residual_mode: str = "legacy_zero_proj",
        rngs: nnx.Rngs,
    ):
        if num_perception_slots != 16 or num_views != 2:
            raise ValueError("SIF v1 requires exactly 16 object channels and two views")
        if num_action_slots != 8 or num_relations != 8 or slot_iterations != 3:
            raise ValueError("SIF v1 requires Kact=8, R=8, and three refinements")
        if residual_mode not in ("legacy_zero_proj", "tanh_gate_v2"):
            raise ValueError(f"Unsupported SIF residual mode: {residual_mode!r}")
        self.embedding_dim = embedding_dim
        self.num_perception_slots = num_perception_slots
        self.num_action_slots = num_action_slots
        self.num_relations = num_relations
        self.num_views = num_views
        self.slot_iterations = slot_iterations
        self.residual_mode = residual_mode
        self.slot_queries = nnx.Param(self._make_queries(num_perception_slots, embedding_dim, phase=0.0))
        self.relation_queries = nnx.Param(self._make_queries(num_relations, embedding_dim, phase=0.5))
        self.task_query = nnx.Linear(embedding_dim, embedding_dim, rngs=rngs)
        self.key_proj = nnx.Linear(embedding_dim, embedding_dim, rngs=rngs)
        self.value_proj = nnx.Linear(embedding_dim, embedding_dim, rngs=rngs)
        self.slot_query_proj = nnx.Linear(embedding_dim, embedding_dim, rngs=rngs)
        self.slot_update_proj = nnx.Linear(embedding_dim, embedding_dim, rngs=rngs)
        self.carry_proj = nnx.Linear(embedding_dim, embedding_dim, rngs=rngs)
        self.relation_proj = nnx.Linear(3 * embedding_dim, embedding_dim, rngs=rngs)
        self.geometry_proj = nnx.Linear(6, embedding_dim, rngs=rngs)
        self.relation_query = nnx.Linear(embedding_dim, embedding_dim, rngs=rngs)
        self.fusion_query = nnx.Linear(embedding_dim, embedding_dim, rngs=rngs)
        self.fusion_key = nnx.Linear(embedding_dim, embedding_dim, rngs=rngs)
        self.fusion_value = nnx.Linear(embedding_dim, embedding_dim, rngs=rngs)
        self.residual_proj = nnx.Linear(embedding_dim, embedding_dim, rngs=rngs)
        self.background_query = nnx.Param(jnp.zeros((embedding_dim,), dtype=jnp.float32))
        self.background_bias = nnx.Param(jnp.log(jnp.asarray(256.0, dtype=jnp.float32)))
        self.identity_proj = IdentityProjection(embedding_dim, rngs=rngs)
        self.relevance_head = nnx.Linear(embedding_dim, num_views, rngs=rngs)
        if residual_mode == "legacy_zero_proj":
            self.residual_proj.kernel.value = jnp.zeros_like(self.residual_proj.kernel.value)
        else:
            self.residual_proj.kernel.value = 0.01 * self.residual_proj.kernel.value
            self.residual_gate = nnx.Param(jnp.asarray(0.0, dtype=jnp.float32))
        self.residual_proj.bias.value = jnp.zeros_like(self.residual_proj.bias.value)
        self._pair_indices = tuple(
            (left, right) for left in range(num_action_slots) for right in range(num_action_slots) if left != right
        )

    def _competitive_field_attention(
        self,
        slots: jax.Array,
        keys: jax.Array,
        values: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        batch_size, num_tokens, _ = keys.shape
        tokens_per_view = num_tokens // self.num_views
        if tokens_per_view != FIELD_SIDE * FIELD_SIDE:
            raise ValueError(f"SIF v1 requires 256 patches per view, got {tokens_per_view}")
        field = None
        log_field = None
        pool = None
        background_logits = None
        object_logits = None
        view_values = values.reshape(batch_size, self.num_views, tokens_per_view, self.embedding_dim)
        for _ in range(self.slot_iterations):
            object_queries = _torfa.rms_normalize(self.slot_query_proj(_torfa.rms_normalize(slots)))
            object_logits = jnp.einsum("bkd,bnd->bkn", object_queries, keys) / math.sqrt(self.embedding_dim)
            background_logits = jnp.einsum(
                "d,bnd->bn", self.background_query.value.astype(jnp.float32), keys.astype(jnp.float32)
            ) / math.sqrt(self.embedding_dim) + self.background_bias.value.astype(jnp.float32)
            log_categorical = jax.nn.log_softmax(
                jnp.concatenate([background_logits[:, None], object_logits], axis=1),
                axis=1,
            )
            log_field = log_categorical.reshape(
                batch_size, NUM_FIELD_CHANNELS, self.num_views, tokens_per_view
            ).transpose(0, 2, 1, 3)
            field = jnp.exp(log_field)
            pool = mass_normalized_field_pool(log_field[:, :, 1:], view_values)
            slots = _torfa.rms_normalize(slots + self.slot_update_proj(_torfa.rms_normalize(pool)))
        assert field is not None
        assert log_field is not None
        assert pool is not None
        assert background_logits is not None
        assert object_logits is not None
        log_absence = categorical_object_log_absence(
            background_logits,
            object_logits,
            num_views=self.num_views,
        )
        return slots, field, log_field, pool, log_absence

    def __call__(
        self,
        visual_tokens: jax.Array,
        language_tokens: jax.Array | None = None,
        language_mask: jax.Array | None = None,
        fusion_tokens: jax.Array | None = None,
        fusion_mask: jax.Array | None = None,
        **labels,
    ) -> SifOutput:
        del labels
        temporal_tokens = visual_tokens[:, None] if visual_tokens.ndim == 3 else visual_tokens
        batch_size, num_frames, num_tokens, _ = temporal_tokens.shape
        if num_frames != 3 or num_tokens != self.num_views * FIELD_SIDE * FIELD_SIDE:
            raise ValueError("SIF v1 requires three frames and two 16x16 patch fields")
        normalized_tokens = _torfa.rms_normalize(temporal_tokens)
        if language_tokens is None:
            task_context = jnp.mean(normalized_tokens, axis=(1, 2))
        else:
            task_context = _torfa._masked_mean(  # noqa: SLF001
                _torfa.rms_normalize(language_tokens), language_mask
            )
        task_context = _torfa.rms_normalize(task_context)
        task_query = _torfa.rms_normalize(self.task_query(task_context))

        carry = jnp.broadcast_to(
            self.slot_queries.value[None],
            (batch_size, self.num_perception_slots, self.embedding_dim),
        )
        temporal_slots = []
        temporal_fields = []
        temporal_log_fields = []
        temporal_pools = []
        temporal_log_absence = []
        final_keys = None
        final_values = None
        for frame_tokens in jnp.moveaxis(normalized_tokens, 1, 0):
            patch_relevance_logits = jnp.einsum("bnd,bd->bn", frame_tokens, task_query) / math.sqrt(self.embedding_dim)
            patch_relevance = jax.nn.softmax(patch_relevance_logits, axis=-1)
            relevant_tokens = _torfa.rms_normalize(
                frame_tokens + num_tokens * patch_relevance[..., None] * task_query[:, None]
            )
            final_keys = _torfa.rms_normalize(self.key_proj(relevant_tokens))
            final_values = _torfa.rms_normalize(self.value_proj(relevant_tokens))
            slots = self.slot_queries.value[None] + task_query[:, None] + self.carry_proj(_torfa.rms_normalize(carry))
            carry, field, log_field, pool, log_absence = self._competitive_field_attention(
                slots, final_keys, final_values
            )
            temporal_slots.append(carry)
            temporal_fields.append(field)
            temporal_log_fields.append(log_field)
            temporal_pools.append(pool)
            temporal_log_absence.append(log_absence)
        assert final_keys is not None
        assert final_values is not None

        perception_slots = jnp.stack(temporal_slots, axis=1)
        channel_first_field = jnp.stack(temporal_fields, axis=1).reshape(
            batch_size, num_frames, self.num_views, NUM_FIELD_CHANNELS, FIELD_SIDE, FIELD_SIDE
        )
        field = jnp.moveaxis(channel_first_field, -3, -1)
        channel_first_log_field = jnp.stack(temporal_log_fields, axis=1).reshape(
            batch_size, num_frames, self.num_views, NUM_FIELD_CHANNELS, FIELD_SIDE, FIELD_SIDE
        )
        log_field = jnp.moveaxis(channel_first_log_field, -3, -1)
        field_pools = jnp.stack(temporal_pools, axis=1)
        object_log_field = channel_first_log_field[..., 1:, :, :]
        object_log_complement = categorical_object_log_complement(channel_first_log_field)
        log_absence = jnp.stack(temporal_log_absence, axis=1)
        presence = -jnp.expm1(log_absence)
        boxes = field_to_tight_box(object_log_field, object_log_complement)
        box_by_object = boxes.transpose(0, 1, 3, 2, 4).reshape(batch_size, num_frames, self.num_perception_slots, 8)
        deltas = jnp.concatenate(
            [jnp.zeros_like(box_by_object[:, :1]), box_by_object[:, 1:] - box_by_object[:, :-1]], axis=1
        )
        identity_embeddings = self.identity_proj(jnp.concatenate([field_pools, box_by_object, deltas], axis=-1))

        relevance_logits = self.relevance_head(_torfa.rms_normalize(perception_slots)).transpose(0, 1, 3, 2)
        _, active_indices = jax.lax.top_k(_active_scores(presence, relevance_logits), self.num_action_slots)
        active_temporal_slots = self._gather_temporal(perception_slots, active_indices)
        active_slots = active_temporal_slots[:, -1]

        pair_indices = jnp.asarray(self._pair_indices, dtype=jnp.int32)
        left, right = pair_indices[:, 0], pair_indices[:, 1]
        left_slots, right_slots = active_slots[:, left], active_slots[:, right]
        pair_content = jnp.concatenate([left_slots, right_slots, left_slots - right_slots], axis=-1)
        geometry = _aggregate_pair_geometry(boxes, presence, active_indices, pair_indices)
        pair_features = _torfa.rms_normalize(
            self.relation_proj(_torfa.rms_normalize(pair_content)) + self.geometry_proj(geometry)
        )
        relation_seeds = (
            self.relation_queries.value[None] + _torfa.rms_normalize(self.relation_query(task_context))[:, None]
        )
        grounded_relations, _ = self._cross_attention(relation_seeds, final_keys, final_values)
        grounded_relations = _torfa.rms_normalize(relation_seeds + grounded_relations)
        relations, relation_attention = self._cross_attention(grounded_relations, pair_features, pair_features)
        relations = _torfa.rms_normalize(relations)
        structured = _torfa.rms_normalize(jnp.concatenate([active_slots, relations], axis=1))

        dense_tokens = temporal_tokens[:, -1] if fusion_tokens is None else fusion_tokens
        dense_mask = (
            jnp.ones(dense_tokens.shape[:2], dtype=jnp.bool_) if fusion_mask is None else fusion_mask.astype(jnp.bool_)
        )
        fusion_context, _ = self._cross_attention(
            _torfa.rms_normalize(self.fusion_query(_torfa.rms_normalize(dense_tokens))),
            _torfa.rms_normalize(self.fusion_key(structured)),
            _torfa.rms_normalize(self.fusion_value(structured)),
        )
        raw_residual = self.residual_proj(_torfa.rms_normalize(fusion_context))
        raw_residual = (raw_residual * dense_mask[..., None]).astype(dense_tokens.dtype)
        residual_gate = self.gate_value()
        residual = (residual_gate * raw_residual).astype(dense_tokens.dtype)
        return SifOutput(
            structured=structured.astype(visual_tokens.dtype),
            raw_residual=raw_residual,
            residual=residual,
            residual_gate=residual_gate,
            raw_residual_rms=_torfa._masked_rms(raw_residual, dense_mask),  # noqa: SLF001
            effective_residual_rms=_torfa._masked_rms(residual, dense_mask),  # noqa: SLF001
            base_token_rms=_torfa._masked_rms(dense_tokens, dense_mask),  # noqa: SLF001
            slots=active_slots,
            perception_slots=perception_slots,
            temporal_slots=active_temporal_slots,
            field=field,
            log_field=log_field,
            field_pools=field_pools,
            presence=presence,
            log_absence=log_absence,
            identity_embeddings=identity_embeddings,
            relation_attention=relation_attention,
            boxes=boxes,
            relevance_logits=relevance_logits,
            active_indices=active_indices,
        )

    @staticmethod
    def _empty_outputs() -> tuple[dict[str, jax.Array], dict[str, jax.Array]]:
        zero = jnp.asarray(0.0, dtype=jnp.float32)
        losses = {
            "box_l1": zero,
            "box_giou": zero,
            "presence_bce": zero,
            "field_ce": zero,
            "field_dice": zero,
            "identity_infonce": zero,
            "relevance_bce": zero,
        }
        metrics = {
            "box_l1_sum": zero,
            "box_count": zero,
            "giou_sum": zero,
            "mask_dice_sum": zero,
            "mask_count": zero,
            "presence_tp": zero,
            "presence_fp": zero,
            "presence_fn": zero,
            "relevance_recalled": zero,
            "relevance_count": zero,
            "temporal_retrieval_correct": zero,
            "temporal_retrieval_count": zero,
            "temporal_retrieval_chance_sum": zero,
            "id_switches": zero,
            "id_switch_count": zero,
            "mean_giou": zero,
            "mask_dice": zero,
            "presence_f1": zero,
            "top8_relevance_recall": zero,
            "temporal_retrieval": zero,
            "temporal_retrieval_chance": zero,
            "id_switch_rate": zero,
        }
        return losses, metrics

    def structural_losses_and_metrics(
        self,
        output: SifOutput,
        *,
        object_boxes: jax.Array | None,
        object_masks: jax.Array | None,
        object_ids: jax.Array | None,
        object_relevance: jax.Array | None,
        object_mask_valid: jax.Array | None,
        segmentation_history: jax.Array | None,
        structural_domain_valid: jax.Array | None,
        track_temperature: float,
        include_metrics: bool = True,
    ) -> tuple[dict[str, jax.Array], dict[str, jax.Array]]:
        losses, metrics = self._empty_outputs()
        if object_boxes is None:
            return losses, metrics
        required = {
            "object_masks": object_masks,
            "object_ids": object_ids,
            "object_relevance": object_relevance,
            "object_mask_valid": object_mask_valid,
            "segmentation_history": segmentation_history,
            "structural_domain_valid": structural_domain_valid,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            raise ValueError(f"SIF v1 requires structural labels: {', '.join(missing)}")

        target_boxes = jnp.asarray(object_boxes, dtype=jnp.float32)
        visible = jnp.asarray(object_masks, dtype=jnp.bool_)
        ids = jnp.asarray(object_ids, dtype=jnp.int32)
        relevance = jnp.asarray(object_relevance, dtype=jnp.float32)
        mask_valid = jnp.asarray(object_mask_valid, dtype=jnp.bool_)
        segmentation = jnp.asarray(segmentation_history)
        domain_valid = jnp.asarray(structural_domain_valid, dtype=jnp.bool_)
        visible &= domain_valid[..., None]
        mask_valid &= domain_valid[..., None]
        target_nonpadding = jnp.any(visible, axis=(1, 2))

        pair_targets, pair_weights = build_pairwise_field_targets(
            segmentation,
            target_boxes,
            visible,
            ids,
            mask_valid,
            domain_valid,
        )
        channel_first_field = jnp.moveaxis(output.field, -1, -3)
        channel_first_log_field = jnp.moveaxis(output.log_field, -1, -3)
        object_field = channel_first_field[..., 1:, :, :]
        object_log_field = channel_first_log_field[..., 1:, :, :]
        object_log_complement = categorical_object_log_complement(channel_first_log_field)
        costs = sif_pair_cost(
            output.boxes,
            object_log_field,
            object_log_complement,
            target_boxes,
            visible,
            pair_targets,
            pair_weights,
            target_nonpadding,
        )
        target_indices, matched_valid = _arrange_assignments(costs, target_nonpadding, self.num_perception_slots)
        matched_boxes = _gather_targets(target_boxes, target_indices)
        matched_visible = _gather_targets(visible, target_indices) & matched_valid[:, None, None, :]
        matched_ids = _gather_targets(ids, target_indices)
        matched_relevance = _gather_targets(relevance, target_indices)
        matched_mask_valid = _gather_targets(mask_valid, target_indices) & matched_visible

        box_l1 = jnp.mean(jnp.abs(output.boxes - matched_boxes), axis=-1)
        box_count = jnp.sum(matched_visible)
        losses["box_l1"] = jnp.sum(jnp.where(matched_visible, box_l1, 0.0)) / box_count
        safe_boxes = jnp.where(matched_visible[..., None], matched_boxes, jnp.asarray([0.0, 0.0, 1.0, 1.0]))
        aligned_giou = _aligned_generalized_iou(output.boxes, safe_boxes)
        losses["box_giou"] = jnp.sum(jnp.where(matched_visible, 1.0 - aligned_giou, 0.0)) / box_count

        presence_target = matched_visible.astype(jnp.float32)
        presence_bce = bernoulli_nll_from_log_absence(output.log_absence, presence_target)
        presence_domain = jnp.broadcast_to(domain_valid[..., None], output.presence.shape)
        losses["presence_bce"] = jnp.sum(jnp.where(presence_domain, presence_bce, 0.0)) / jnp.sum(presence_domain)

        categorical_target, categorical_weight = build_categorical_field_targets(
            segmentation,
            target_boxes,
            visible,
            ids,
            mask_valid,
            domain_valid,
            target_indices,
            matched_valid,
        )
        field_ce = -jnp.sum(categorical_target * channel_first_log_field, axis=3)
        losses["field_ce"] = jnp.sum(field_ce * categorical_weight) / jnp.sum(categorical_weight)

        dice, target_mass = assigned_categorical_field_dice(
            object_field,
            categorical_target,
            categorical_weight,
        )
        valid_dice = matched_mask_valid & (target_mass > 0.0)
        dice_count = jnp.sum(valid_dice)
        losses["field_dice"] = jnp.sum(jnp.where(valid_dice, 1.0 - dice, 0.0)) / dice_count

        frame_ids = jnp.max(jnp.where(matched_visible, matched_ids, 0), axis=2)
        frame_valid = jnp.any(matched_visible, axis=2) & (frame_ids > 0)
        losses["identity_infonce"] = _identity_info_nce(
            output.identity_embeddings,
            frame_ids,
            frame_valid,
            track_temperature,
        )
        relevance_values = jax.nn.softplus(output.relevance_logits) - matched_relevance * output.relevance_logits
        losses["relevance_bce"] = jnp.sum(jnp.where(matched_visible, relevance_values, 0.0)) / box_count

        if not include_metrics:
            return losses, metrics

        metrics["box_l1_sum"] = jnp.sum(jnp.where(matched_visible, box_l1, 0.0))
        metrics["box_count"] = box_count.astype(jnp.float32)
        metrics["giou_sum"] = jnp.sum(jnp.where(matched_visible, aligned_giou, 0.0))
        metrics["mean_giou"] = metrics["giou_sum"] / metrics["box_count"]
        metrics["mask_dice_sum"] = jnp.sum(jnp.where(valid_dice, dice, 0.0))
        metrics["mask_count"] = dice_count.astype(jnp.float32)
        metrics["mask_dice"] = metrics["mask_dice_sum"] / metrics["mask_count"]
        predicted_presence = output.presence >= 0.5
        metrics["presence_tp"] = jnp.sum((predicted_presence & matched_visible & presence_domain).astype(jnp.float32))
        metrics["presence_fp"] = jnp.sum((predicted_presence & ~matched_visible & presence_domain).astype(jnp.float32))
        metrics["presence_fn"] = jnp.sum((~predicted_presence & matched_visible & presence_domain).astype(jnp.float32))
        metrics["presence_f1"] = (
            2.0
            * metrics["presence_tp"]
            / (2.0 * metrics["presence_tp"] + metrics["presence_fp"] + metrics["presence_fn"])
        )
        slot_relevant = jnp.any((matched_relevance > 0.5) & matched_visible, axis=(1, 2))
        active_relevant = jnp.take_along_axis(slot_relevant, output.active_indices, axis=-1)
        metrics["relevance_recalled"] = jnp.sum(active_relevant.astype(jnp.float32))
        metrics["relevance_count"] = jnp.sum(slot_relevant.astype(jnp.float32))
        metrics["top8_relevance_recall"] = metrics["relevance_recalled"] / metrics["relevance_count"]

        frame_costs = frame_restricted_sif_pair_cost(
            output.boxes,
            object_log_field,
            object_log_complement,
            target_boxes,
            visible,
            pair_targets,
            pair_weights,
            jnp.any(visible, axis=2),
        ).reshape((-1, self.num_perception_slots, target_boxes.shape[-2]))
        frame_target_indices, frame_matched = _arrange_assignments(
            frame_costs,
            jnp.any(visible, axis=2).reshape((-1, visible.shape[-1])),
            self.num_perception_slots,
        )
        frame_target_indices = frame_target_indices.reshape((*target_boxes.shape[:2], self.num_perception_slots))
        frame_matched = frame_matched.reshape((*target_boxes.shape[:2], self.num_perception_slots))
        frame_view_indices = jnp.broadcast_to(
            frame_target_indices[:, :, None, :],
            (*target_boxes.shape[:3], self.num_perception_slots),
        )
        frame_matched_ids = jnp.take_along_axis(ids, frame_view_indices, axis=3)
        frame_matched_visible = frame_matched[:, :, None, :] & jnp.take_along_axis(visible, frame_view_indices, axis=3)
        frame_ids = jnp.max(jnp.where(frame_matched_visible, frame_matched_ids, 0), axis=2)
        frame_valid = jnp.any(frame_matched_visible, axis=2) & (frame_ids > 0)
        target_numbers = jnp.arange(target_boxes.shape[3])
        prediction_matches_target = (
            frame_target_indices[..., :, None] == target_numbers[None, None, None, :]
        ) & frame_matched[..., :, None]
        target_slots = jnp.argmax(prediction_matches_target, axis=-2)
        target_matched = jnp.any(prediction_matches_target, axis=-2)
        target_ids = jnp.max(jnp.where(visible, ids, 0), axis=2)
        target_visible = jnp.any(visible, axis=2) & (target_ids > 0)
        metrics.update(
            _torfa._adjacent_tracking_metric_totals(  # noqa: SLF001
                output.identity_embeddings,
                frame_ids,
                frame_valid,
                target_slots,
                target_matched,
                target_ids,
                target_visible,
            )
        )
        metrics["temporal_retrieval"] = metrics["temporal_retrieval_correct"] / metrics["temporal_retrieval_count"]
        metrics["temporal_retrieval_chance"] = (
            metrics["temporal_retrieval_chance_sum"] / metrics["temporal_retrieval_count"]
        )
        metrics["id_switch_rate"] = metrics["id_switches"] / metrics["id_switch_count"]
        return losses, metrics

    def structural_losses(self, output: SifOutput, **kwargs) -> dict[str, jax.Array]:
        losses, _ = self.structural_losses_and_metrics(output, include_metrics=False, **kwargs)
        return losses
