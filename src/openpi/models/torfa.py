"""Native JAX/NNX temporal object-relation adapter for pi0.5."""

from __future__ import annotations

import dataclasses
import math

import flax.nnx as nnx
import jax
import jax.numpy as jnp

from openpi.models.hungarian import match_padded


@dataclasses.dataclass
class TorfaOutput:
    structured: jax.Array
    residual: jax.Array
    slots: jax.Array
    perception_slots: jax.Array
    temporal_slots: jax.Array
    slot_attention: jax.Array
    relation_attention: jax.Array
    boxes: jax.Array
    objectness_logits: jax.Array
    relevance_logits: jax.Array
    active_indices: jax.Array


def rms_normalize(values: jax.Array, *, eps: float = 1e-6) -> jax.Array:
    """Standard parameter-free RMS normalization with unit feature RMS."""
    values = values.astype(jnp.float32)
    scale = jnp.sqrt(jnp.mean(jnp.square(values), axis=-1, keepdims=True) + eps)
    return values / scale


def _masked_mean(values: jax.Array, mask: jax.Array | None) -> jax.Array:
    if mask is None:
        return jnp.mean(values, axis=1)
    weights = mask.astype(values.dtype)
    denominator = jnp.maximum(jnp.sum(weights, axis=1, keepdims=True), 1.0)
    return jnp.sum(values * weights[..., None], axis=1) / denominator


def _sigmoid_bce(logits: jax.Array, targets: jax.Array) -> jax.Array:
    return jax.nn.softplus(logits) - targets.astype(logits.dtype) * logits


def _masked_average(values: jax.Array, mask: jax.Array) -> jax.Array:
    weights = mask.astype(values.dtype)
    return jnp.sum(values * weights) / jnp.maximum(jnp.sum(weights), 1.0)


def _xywh_to_xyxy(boxes: jax.Array) -> jax.Array:
    return jnp.concatenate([boxes[..., :2], boxes[..., :2] + boxes[..., 2:]], axis=-1)


def _pairwise_generalized_iou(predicted: jax.Array, targets: jax.Array) -> jax.Array:
    predicted = _xywh_to_xyxy(predicted)
    targets = _xywh_to_xyxy(targets)
    predicted = predicted[..., :, None, :]
    targets = targets[..., None, :, :]
    intersection_min = jnp.maximum(predicted[..., :2], targets[..., :2])
    intersection_max = jnp.minimum(predicted[..., 2:], targets[..., 2:])
    intersection = jnp.prod(jnp.maximum(intersection_max - intersection_min, 0.0), axis=-1)
    predicted_area = jnp.prod(jnp.maximum(predicted[..., 2:] - predicted[..., :2], 0.0), axis=-1)
    target_area = jnp.prod(jnp.maximum(targets[..., 2:] - targets[..., :2], 0.0), axis=-1)
    union = predicted_area + target_area - intersection
    iou = intersection / jnp.maximum(union, 1e-6)
    enclosing_min = jnp.minimum(predicted[..., :2], targets[..., :2])
    enclosing_max = jnp.maximum(predicted[..., 2:], targets[..., 2:])
    enclosing = jnp.prod(jnp.maximum(enclosing_max - enclosing_min, 0.0), axis=-1)
    return iou - (enclosing - union) / jnp.maximum(enclosing, 1e-6)


def _aligned_generalized_iou(predicted: jax.Array, targets: jax.Array) -> jax.Array:
    pairwise = _pairwise_generalized_iou(predicted, targets)
    return jnp.diagonal(pairwise, axis1=-2, axis2=-1)


def _relative_geometry(left: jax.Array, right: jax.Array) -> jax.Array:
    left_center = left[..., :2] + 0.5 * left[..., 2:]
    right_center = right[..., :2] + 0.5 * right[..., 2:]
    delta = right_center - left_center
    log_scale = jnp.log(jnp.maximum(right[..., 2:], 1e-4) / jnp.maximum(left[..., 2:], 1e-4))
    left_xyxy = _xywh_to_xyxy(left)
    right_xyxy = _xywh_to_xyxy(right)
    intersection = jnp.prod(
        jnp.maximum(
            jnp.minimum(left_xyxy[..., 2:], right_xyxy[..., 2:]) - jnp.maximum(left_xyxy[..., :2], right_xyxy[..., :2]),
            0.0,
        ),
        axis=-1,
    )
    left_area = jnp.prod(left[..., 2:], axis=-1)
    right_area = jnp.prod(right[..., 2:], axis=-1)
    iou = intersection / jnp.maximum(left_area + right_area - intersection, 1e-6)
    distance = jnp.linalg.norm(delta, axis=-1)
    return jnp.concatenate([delta, log_scale, iou[..., None], distance[..., None]], axis=-1)


def _joint_active_scores(objectness_logits: jax.Array, relevance_logits: jax.Array) -> jax.Array:
    """Aggregate object evidence across every frame and valid camera view."""
    evidence = jax.nn.sigmoid(objectness_logits) * jax.nn.sigmoid(relevance_logits)
    return 1.0 - jnp.prod(1.0 - evidence, axis=(1, 2))


def _aggregate_pair_geometry(
    boxes: jax.Array,
    objectness_logits: jax.Array,
    active_indices: jax.Array,
    pair_indices: jax.Array,
) -> jax.Array:
    """Aggregate view-specific pair geometry with visibility and recency."""
    batch_size, num_frames, num_views, _, _ = boxes.shape
    num_active = active_indices.shape[-1]
    box_indices = jnp.broadcast_to(
        active_indices[:, None, None, :, None],
        (batch_size, num_frames, num_views, num_active, 4),
    )
    active_boxes = jnp.take_along_axis(boxes, box_indices, axis=3)
    objectness_indices = jnp.broadcast_to(
        active_indices[:, None, None],
        (batch_size, num_frames, num_views, num_active),
    )
    active_objectness = jax.nn.sigmoid(jnp.take_along_axis(objectness_logits, objectness_indices, axis=3))
    left_indices, right_indices = pair_indices[:, 0], pair_indices[:, 1]
    geometry = _relative_geometry(active_boxes[..., left_indices, :], active_boxes[..., right_indices, :])
    endpoint_visibility = active_objectness[..., left_indices] * active_objectness[..., right_indices]
    recency = jnp.linspace(1.0 / num_frames, 1.0, num_frames, dtype=jnp.float32)[None, :, None, None]
    weights = endpoint_visibility.astype(jnp.float32) * recency
    denominator = jnp.maximum(jnp.sum(weights, axis=(1, 2)), 1e-6)
    return jnp.sum(geometry.astype(jnp.float32) * weights[..., None], axis=(1, 2)) / denominator[..., None]


def _temporal_info_nce(
    embeddings: jax.Array,
    object_ids: jax.Array,
    valid: jax.Array,
    temperature: float,
) -> jax.Array:
    """Adjacent-frame multi-positive InfoNCE with negatives from the full batch."""
    if embeddings.shape[1] < 2:
        return jnp.asarray(0.0, dtype=jnp.float32)

    embeddings = embeddings.astype(jnp.float32)
    embeddings = embeddings / jnp.maximum(jnp.linalg.norm(embeddings, axis=-1, keepdims=True), 1e-6)
    batch_size, _, num_slots, feature_dim = embeddings.shape
    batch_ids = jnp.repeat(jnp.arange(batch_size), num_slots)

    def directional(anchor_embeddings, anchor_ids, anchor_valid, candidate_embeddings, candidate_ids, candidate_valid):
        anchors = anchor_embeddings.reshape((-1, feature_dim))
        candidates = candidate_embeddings.reshape((-1, feature_dim))
        anchor_ids = anchor_ids.reshape((-1,))
        candidate_ids = candidate_ids.reshape((-1,))
        anchor_valid = anchor_valid.reshape((-1,))
        candidate_valid = candidate_valid.reshape((-1,))
        logits = jnp.einsum("ad,cd->ac", anchors, candidates) / temperature
        same_object = anchor_ids[:, None] == candidate_ids[None, :]
        same_batch = batch_ids[:, None] == batch_ids[None, :]
        positives = same_object & same_batch & anchor_valid[:, None] & candidate_valid[None, :]
        candidates_mask = candidate_valid[None, :]
        log_denominator = jax.nn.logsumexp(jnp.where(candidates_mask, logits, -1e9), axis=-1)
        log_numerator = jax.nn.logsumexp(jnp.where(positives, logits, -1e9), axis=-1)
        has_positive = anchor_valid & jnp.any(positives, axis=-1)
        return _masked_average(log_denominator - log_numerator, has_positive)

    losses = []
    for frame in range(embeddings.shape[1] - 1):
        losses.append(
            directional(
                embeddings[:, frame],
                object_ids[:, frame],
                valid[:, frame],
                embeddings[:, frame + 1],
                object_ids[:, frame + 1],
                valid[:, frame + 1],
            )
        )
        losses.append(
            directional(
                embeddings[:, frame + 1],
                object_ids[:, frame + 1],
                valid[:, frame + 1],
                embeddings[:, frame],
                object_ids[:, frame],
                valid[:, frame],
            )
        )
    return jnp.mean(jnp.stack(losses))


class TorfaPrefix(nnx.Module):
    """Task-conditioned competitive slots with temporal carry and relations."""

    def __init__(
        self,
        embedding_dim: int,
        *,
        num_perception_slots: int = 16,
        num_action_slots: int = 8,
        num_relations: int = 8,
        num_views: int = 2,
        slot_iterations: int = 3,
        rngs: nnx.Rngs,
    ):
        if num_perception_slots < num_action_slots:
            raise ValueError("Perception slots must cover all action slots")
        if num_action_slots < 2 or num_relations < 1 or num_views < 1 or slot_iterations < 2:
            raise ValueError("TORFA requires at least two action slots, one relation/view, and two refinements")
        self.embedding_dim = embedding_dim
        self.num_perception_slots = num_perception_slots
        self.num_action_slots = num_action_slots
        self.num_relations = num_relations
        self.num_views = num_views
        self.slot_iterations = slot_iterations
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
        self.box_head = nnx.Linear(embedding_dim, num_views * 4, rngs=rngs)
        self.objectness_head = nnx.Linear(embedding_dim, num_views, rngs=rngs)
        self.relevance_head = nnx.Linear(embedding_dim, num_views, rngs=rngs)
        self.residual_proj.kernel.value = jnp.zeros_like(self.residual_proj.kernel.value)
        self.residual_proj.bias.value = jnp.zeros_like(self.residual_proj.bias.value)
        self._pair_indices = tuple(
            (left, right) for left in range(num_action_slots) for right in range(num_action_slots) if left != right
        )

    @staticmethod
    def _make_queries(num_queries: int, dim: int, *, phase: float) -> jax.Array:
        positions = jnp.arange(num_queries, dtype=jnp.float32)[:, None] + phase
        frequencies = jnp.arange(dim, dtype=jnp.float32)[None, :] + 1.0
        return 0.02 * jnp.sin(positions * frequencies / float(dim))

    @staticmethod
    def _cross_attention(queries: jax.Array, keys: jax.Array, values: jax.Array) -> tuple[jax.Array, jax.Array]:
        logits = jnp.einsum("bqd,bnd->bqn", queries, keys) / math.sqrt(keys.shape[-1])
        weights = jax.nn.softmax(logits, axis=-1)
        return jnp.einsum("bqn,bnd->bqd", weights, values), weights

    def _competitive_slot_attention(
        self, slots: jax.Array, keys: jax.Array, values: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        competition = None
        for _ in range(self.slot_iterations):
            queries = rms_normalize(self.slot_query_proj(rms_normalize(slots)))
            logits = jnp.einsum("bkd,bnd->bkn", queries, keys) / math.sqrt(self.embedding_dim)
            competition = jax.nn.softmax(logits, axis=1)
            weights = competition / jnp.maximum(jnp.sum(competition, axis=-1, keepdims=True), 1e-6)
            updates = jnp.einsum("bkn,bnd->bkd", weights, values)
            slots = rms_normalize(slots + self.slot_update_proj(rms_normalize(updates)))
        assert competition is not None
        return slots, competition

    @staticmethod
    def _gather_temporal(values: jax.Array, indices: jax.Array) -> jax.Array:
        gather_indices = jnp.broadcast_to(
            indices[:, None, :, None],
            (values.shape[0], values.shape[1], indices.shape[1], values.shape[-1]),
        )
        return jnp.take_along_axis(values, gather_indices, axis=2)

    def __call__(
        self,
        visual_tokens: jax.Array,
        language_tokens: jax.Array | None = None,
        language_mask: jax.Array | None = None,
        fusion_tokens: jax.Array | None = None,
        fusion_mask: jax.Array | None = None,
        **labels,
    ) -> TorfaOutput:
        del labels
        temporal_tokens = visual_tokens[:, None] if visual_tokens.ndim == 3 else visual_tokens
        batch_size, num_frames, num_tokens, _ = temporal_tokens.shape
        if num_tokens % self.num_views:
            raise ValueError(f"{num_tokens} visual tokens cannot be divided across {self.num_views} views")
        tokens_per_view = num_tokens // self.num_views
        normalized_tokens = rms_normalize(temporal_tokens)
        if language_tokens is None:
            task_context = jnp.mean(normalized_tokens, axis=(1, 2))
        else:
            task_context = _masked_mean(rms_normalize(language_tokens), language_mask)
        task_context = rms_normalize(task_context)
        task_query = rms_normalize(self.task_query(task_context))

        carry = jnp.broadcast_to(
            self.slot_queries.value[None],
            (batch_size, self.num_perception_slots, self.embedding_dim),
        )
        temporal_slots = []
        temporal_attention = []
        final_keys = None
        final_values = None
        for frame_tokens in jnp.moveaxis(normalized_tokens, 1, 0):
            relevance_logits = jnp.einsum("bnd,bd->bn", frame_tokens, task_query) / math.sqrt(self.embedding_dim)
            patch_relevance = jax.nn.softmax(relevance_logits, axis=-1)
            relevant_tokens = rms_normalize(
                frame_tokens + num_tokens * patch_relevance[..., None] * task_query[:, None]
            )
            final_keys = rms_normalize(self.key_proj(relevant_tokens))
            final_values = rms_normalize(self.value_proj(relevant_tokens))
            slots = self.slot_queries.value[None] + task_query[:, None] + self.carry_proj(rms_normalize(carry))
            carry, attention = self._competitive_slot_attention(slots, final_keys, final_values)
            temporal_slots.append(carry)
            temporal_attention.append(
                attention.reshape(
                    batch_size,
                    self.num_perception_slots,
                    self.num_views,
                    tokens_per_view,
                ).transpose(0, 2, 1, 3)
            )
        assert final_keys is not None
        assert final_values is not None

        perception_slots = jnp.stack(temporal_slots, axis=1)
        slot_attention = jnp.stack(temporal_attention, axis=1)
        boxes = (
            jax.nn.sigmoid(self.box_head(rms_normalize(perception_slots)))
            .reshape(batch_size, num_frames, self.num_perception_slots, self.num_views, 4)
            .transpose(0, 1, 3, 2, 4)
        )
        objectness_logits = self.objectness_head(rms_normalize(perception_slots)).transpose(0, 1, 3, 2)
        relevance_logits = self.relevance_head(rms_normalize(perception_slots)).transpose(0, 1, 3, 2)
        active_scores = _joint_active_scores(objectness_logits, relevance_logits)
        _, active_indices = jax.lax.top_k(active_scores, self.num_action_slots)
        active_temporal_slots = self._gather_temporal(perception_slots, active_indices)
        active_slots = active_temporal_slots[:, -1]

        pair_indices = jnp.asarray(self._pair_indices, dtype=jnp.int32)
        left_indices, right_indices = pair_indices[:, 0], pair_indices[:, 1]
        left_slots, right_slots = active_slots[:, left_indices], active_slots[:, right_indices]
        pair_content = jnp.concatenate([left_slots, right_slots, left_slots - right_slots], axis=-1)
        geometry = _aggregate_pair_geometry(boxes, objectness_logits, active_indices, pair_indices)
        pair_features = rms_normalize(self.relation_proj(rms_normalize(pair_content)) + self.geometry_proj(geometry))

        relation_seeds = self.relation_queries.value[None] + rms_normalize(self.relation_query(task_context))[:, None]
        grounded_relations, _ = self._cross_attention(relation_seeds, final_keys, final_values)
        grounded_relations = rms_normalize(relation_seeds + grounded_relations)
        relations, relation_attention = self._cross_attention(grounded_relations, pair_features, pair_features)
        relations = rms_normalize(relations)
        structured = rms_normalize(jnp.concatenate([active_slots, relations], axis=1))
        dense_tokens = temporal_tokens[:, -1] if fusion_tokens is None else fusion_tokens
        dense_mask = (
            jnp.ones(dense_tokens.shape[:2], dtype=jnp.bool_) if fusion_mask is None else fusion_mask.astype(jnp.bool_)
        )
        fusion_queries = rms_normalize(self.fusion_query(rms_normalize(dense_tokens)))
        fusion_keys = rms_normalize(self.fusion_key(structured))
        fusion_values = rms_normalize(self.fusion_value(structured))
        fusion_context, _ = self._cross_attention(fusion_queries, fusion_keys, fusion_values)
        residual = self.residual_proj(rms_normalize(fusion_context))
        residual = (residual * dense_mask[..., None]).astype(dense_tokens.dtype)
        return TorfaOutput(
            structured=structured.astype(visual_tokens.dtype),
            residual=residual,
            slots=active_slots,
            perception_slots=perception_slots,
            temporal_slots=active_temporal_slots,
            slot_attention=slot_attention,
            relation_attention=relation_attention,
            boxes=boxes,
            objectness_logits=objectness_logits,
            relevance_logits=relevance_logits,
            active_indices=active_indices,
        )

    def structural_losses(
        self,
        output: TorfaOutput,
        *,
        object_boxes: jax.Array | None,
        object_masks: jax.Array | None,
        object_ids: jax.Array | None,
        object_relevance: jax.Array | None,
        object_mask_valid: jax.Array | None,
        segmentation_history: jax.Array | None,
        track_temperature: float,
    ) -> dict[str, jax.Array]:
        zero = jnp.asarray(0.0, dtype=jnp.float32)
        losses = {
            "box_l1": zero,
            "box_giou": zero,
            "objectness": zero,
            "mask_bce": zero,
            "mask_dice": zero,
            "tracking": zero,
            "relevance": zero,
        }
        if object_boxes is None or object_masks is None:
            return losses

        predicted_boxes = output.boxes.astype(jnp.float32)
        target_boxes = jnp.asarray(object_boxes, dtype=jnp.float32)
        target_valid = jnp.asarray(object_masks, dtype=jnp.bool_)
        num_predictions = predicted_boxes.shape[-2]
        l1_cost = jnp.sum(jnp.abs(predicted_boxes[..., :, None, :] - target_boxes[..., None, :, :]), axis=-1)
        matching_cost = l1_cost + (1.0 - _pairwise_generalized_iou(predicted_boxes, target_boxes))
        visibility = target_valid[..., None, :].astype(jnp.float32)
        window_cost = jnp.sum(matching_cost * visibility, axis=(1, 2))
        visibility_count = jnp.sum(visibility, axis=(1, 2))
        window_cost = window_cost / jnp.maximum(visibility_count, 1.0)
        window_valid = jnp.any(target_valid, axis=(1, 2))
        rows, columns, pair_valid = jax.vmap(match_padded)(window_cost, window_valid)

        def arrange(row_indices, column_indices, valid_pairs):
            targets_by_prediction = jnp.zeros((num_predictions,), dtype=jnp.int32).at[row_indices].set(column_indices)
            valid_by_prediction = jnp.zeros((num_predictions,), dtype=jnp.bool_).at[row_indices].set(valid_pairs)
            return targets_by_prediction, valid_by_prediction

        window_target_indices, window_matched_valid = jax.vmap(arrange)(rows, columns, pair_valid)
        target_indices = jnp.broadcast_to(
            window_target_indices[:, None, None],
            (*predicted_boxes.shape[:3], num_predictions),
        )
        matched_valid = jnp.broadcast_to(
            window_matched_valid[:, None, None],
            (*predicted_boxes.shape[:3], num_predictions),
        )
        target_visibility = jnp.take_along_axis(target_valid, target_indices, axis=-1)
        matched_view_valid = matched_valid & target_visibility
        box_indices = jnp.broadcast_to(target_indices[..., None], (*target_indices.shape, 4))
        matched_boxes = jnp.take_along_axis(target_boxes, box_indices, axis=-2)
        losses["box_l1"] = _masked_average(
            jnp.mean(jnp.abs(predicted_boxes - matched_boxes), axis=-1), matched_view_valid
        )
        losses["box_giou"] = _masked_average(
            1.0 - _aligned_generalized_iou(predicted_boxes, matched_boxes), matched_view_valid
        )
        losses["objectness"] = jnp.mean(
            _sigmoid_bce(output.objectness_logits.astype(jnp.float32), matched_view_valid.astype(jnp.float32))
        )

        if object_relevance is not None:
            relevance_targets = jnp.take_along_axis(
                jnp.asarray(object_relevance, dtype=jnp.float32), target_indices, axis=-1
            )
            losses["relevance"] = _masked_average(
                _sigmoid_bce(output.relevance_logits.astype(jnp.float32), relevance_targets), matched_view_valid
            )

        matched_ids = None
        if object_ids is not None:
            matched_ids = jnp.take_along_axis(jnp.asarray(object_ids, dtype=jnp.int32), target_indices, axis=-1)
            frame_ids = jnp.max(jnp.where(matched_view_valid, matched_ids, 0), axis=2)
            frame_valid = jnp.any(matched_view_valid, axis=2) & (frame_ids > 0)
            losses["tracking"] = _temporal_info_nce(
                output.perception_slots,
                frame_ids,
                frame_valid,
                track_temperature,
            )

        if segmentation_history is not None and object_mask_valid is not None and matched_ids is not None:
            segmentation = jnp.asarray(segmentation_history)
            patch_count = output.slot_attention.shape[-1]
            patch_side = math.isqrt(patch_count)
            if patch_side * patch_side != patch_count:
                raise ValueError(f"Slot attention patch count {patch_count} is not square")
            target_segmentation = (segmentation[..., None, :, :] == matched_ids[..., None, None]).astype(jnp.float32)
            target_segmentation = jax.image.resize(
                target_segmentation,
                (*target_segmentation.shape[:-2], patch_side, patch_side),
                method="linear",
                antialias=True,
            )
            predicted_segmentation = jnp.clip(
                output.slot_attention.reshape((*output.slot_attention.shape[:-1], patch_side, patch_side)),
                1e-5,
                1.0 - 1e-5,
            )
            valid_mask_targets = jnp.take_along_axis(
                jnp.asarray(object_mask_valid, dtype=jnp.bool_), target_indices, axis=-1
            )
            valid_mask_targets = matched_view_valid & valid_mask_targets
            valid_mask_targets &= jnp.sum(target_segmentation, axis=(-2, -1)) > 0
            pixel_bce = -(
                target_segmentation * jnp.log(predicted_segmentation)
                + (1.0 - target_segmentation) * jnp.log1p(-predicted_segmentation)
            )
            losses["mask_bce"] = _masked_average(jnp.mean(pixel_bce, axis=(-2, -1)), valid_mask_targets)
            intersection = jnp.sum(predicted_segmentation * target_segmentation, axis=(-2, -1))
            denominator = jnp.sum(predicted_segmentation, axis=(-2, -1)) + jnp.sum(target_segmentation, axis=(-2, -1))
            losses["mask_dice"] = _masked_average(
                1.0 - (2.0 * intersection + 1.0) / (denominator + 1.0), valid_mask_targets
            )

        return losses
