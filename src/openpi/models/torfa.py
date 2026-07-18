"""Native JAX/NNX temporal object-relation adapter for pi0.5.

TORFA operates on dense SigLIP embeddings and keeps the official flow-matching
action expert intact. Its structured output is projected to a zero-initialized
residual injected into an existing image-token window, so the initial function
is exactly the pi0.5 baseline.
"""

from __future__ import annotations

import dataclasses
import math

import flax.nnx as nnx
import jax
import jax.numpy as jnp


@dataclasses.dataclass
class TorfaOutput:
    structured: jax.Array
    residual: jax.Array
    slots: jax.Array
    slot_attention: jax.Array
    relation_attention: jax.Array
    temporal_slots: jax.Array


def rms_normalize(values: jax.Array, *, eps: float = 1e-6) -> jax.Array:
    """Normalize each feature vector to RMS ``sqrt(feature_dim)`` in float32."""
    values = values.astype(jnp.float32)
    scale = jnp.sqrt(jnp.mean(jnp.square(values), axis=-1, keepdims=True) + eps)
    return values / scale * math.sqrt(values.shape[-1])


def _masked_mean(values: jax.Array, mask: jax.Array | None) -> jax.Array:
    if mask is None:
        return jnp.mean(values, axis=1)
    weights = mask.astype(values.dtype)
    denominator = jnp.maximum(jnp.sum(weights, axis=1, keepdims=True), 1.0)
    return jnp.sum(values * weights[..., None], axis=1) / denominator


class TorfaPrefix(nnx.Module):
    """Task-conditioned slots with recurrent temporal carryover and relations."""

    def __init__(
        self,
        embedding_dim: int,
        *,
        num_slots: int = 8,
        num_relations: int = 8,
        gate_temperature: float = 100.0,
        rngs: nnx.Rngs,
    ):
        if num_slots < 2:
            raise ValueError("TORFA needs at least two object slots for relations")
        if num_relations < 1:
            raise ValueError("TORFA needs at least one relation token")
        if gate_temperature <= 0:
            raise ValueError("TORFA gate temperature must be positive")
        self.embedding_dim = embedding_dim
        self.num_slots = num_slots
        self.num_relations = num_relations
        self.gate_temperature = float(gate_temperature)
        self.slot_queries = nnx.Param(self._make_queries(num_slots, embedding_dim, phase=0.0))
        self.relation_queries = nnx.Param(self._make_queries(num_relations, embedding_dim, phase=0.5))
        self.task_query = nnx.Linear(embedding_dim, embedding_dim, rngs=rngs)
        self.key_proj = nnx.Linear(embedding_dim, embedding_dim, rngs=rngs)
        self.value_proj = nnx.Linear(embedding_dim, embedding_dim, rngs=rngs)
        self.carry_proj = nnx.Linear(embedding_dim, embedding_dim, rngs=rngs)
        self.relation_proj = nnx.Linear(3 * embedding_dim, embedding_dim, rngs=rngs)
        self.relation_query = nnx.Linear(embedding_dim, embedding_dim, rngs=rngs)
        self.residual_proj = nnx.Linear(embedding_dim, embedding_dim, rngs=rngs)
        self.box_head = nnx.Linear(embedding_dim, 4, rngs=rngs)
        # The scalar gate below makes the initial function exactly pi0.5 while
        # retaining a full-scale residual direction for homotopy training.
        self.residual_proj.bias.value = jnp.zeros_like(self.residual_proj.bias.value)
        self.residual_gate = nnx.Param(jnp.asarray(0.0, dtype=jnp.float32))
        self._pair_indices = tuple((i, j) for i in range(num_slots) for j in range(num_slots) if i != j)[:num_relations]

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

    def __call__(
        self,
        visual_tokens: jax.Array,
        language_tokens: jax.Array | None = None,
        language_mask: jax.Array | None = None,
        *,
        object_boxes: jax.Array | None = None,
        object_masks: jax.Array | None = None,
        object_ids: jax.Array | None = None,
    ) -> TorfaOutput:
        del object_boxes, object_masks, object_ids
        temporal_tokens = visual_tokens[:, None, ...] if visual_tokens.ndim == 3 else visual_tokens
        batch_size, _, _, _ = temporal_tokens.shape
        x = rms_normalize(temporal_tokens)
        if language_tokens is None:
            task_context = jnp.mean(x, axis=(1, 2))
        else:
            task_context = _masked_mean(rms_normalize(language_tokens), language_mask)
        task_context = rms_normalize(task_context)
        task_query = rms_normalize(self.task_query(task_context))

        # One recurrent slot state is carried from old to new frames. Language
        # reweights dense patches at every frame before cross-attention.
        carry = jnp.broadcast_to(self.slot_queries.value[None, :, :], (batch_size, self.num_slots, self.embedding_dim))
        temporal_slots = []
        frame_attention = None
        for frame_tokens in jnp.moveaxis(x, 1, 0):
            relevance_logits = jnp.einsum("bnd,bd->bn", frame_tokens, task_query) / math.sqrt(self.embedding_dim)
            relevance = jax.nn.softmax(relevance_logits, axis=-1)
            relevant_tokens = rms_normalize(frame_tokens * (1.0 + relevance[..., None] * frame_tokens.shape[1]))
            keys = rms_normalize(self.key_proj(relevant_tokens))
            values = rms_normalize(self.value_proj(relevant_tokens))
            carry_context = self.carry_proj(rms_normalize(jnp.mean(carry, axis=1)))[:, None, :]
            queries = self.slot_queries.value[None, :, :] + task_query[:, None, :] + carry_context
            carry, frame_attention = self._cross_attention(queries, keys, values)
            carry = rms_normalize(carry)
            temporal_slots.append(carry)
        slots = carry
        assert frame_attention is not None

        pair_indices = jnp.asarray(self._pair_indices, dtype=jnp.int32)
        left = pair_indices[:, 0]
        right = pair_indices[:, 1]
        pair_features = jnp.concatenate(
            [slots[:, left, :], slots[:, right, :], slots[:, left, :] - slots[:, right, :]], axis=-1
        )
        pair_features = rms_normalize(self.relation_proj(rms_normalize(pair_features)))
        relation_queries = (
            self.relation_queries.value[None, :, :] + rms_normalize(self.relation_query(task_context))[:, None, :]
        )
        relations, relation_attention = self._cross_attention(relation_queries, pair_features, pair_features)
        relations = rms_normalize(relations)
        structured = jnp.concatenate([slots, relations], axis=1)
        structured = rms_normalize(structured)
        residual = self.gate_value() * self.residual_proj(structured)
        residual = residual.astype(visual_tokens.dtype)
        return TorfaOutput(
            structured=structured.astype(visual_tokens.dtype),
            residual=residual,
            slots=slots,
            slot_attention=frame_attention,
            relation_attention=relation_attention,
            temporal_slots=jnp.stack(temporal_slots, axis=1),
        )

    def gate_value(self) -> jax.Array:
        """Return the bounded residual scale for the current raw gate."""
        return jnp.tanh(self.residual_gate.value * self.gate_temperature)

    def annotation_loss(
        self,
        slots: jax.Array,
        object_boxes: jax.Array | None,
        object_masks: jax.Array | None,
    ) -> jax.Array:
        """Align slot geometry with trusted LIBERO+ boxes only during training."""
        if object_boxes is None:
            return jnp.asarray(0.0, dtype=slots.dtype)
        boxes = jnp.asarray(object_boxes, dtype=jnp.float32)
        masks = None if object_masks is None else jnp.asarray(object_masks, dtype=jnp.float32)
        if boxes.ndim == 5:
            boxes = boxes[:, -1]
            if masks is not None:
                masks = masks[:, -1]
        if boxes.ndim == 4:
            boxes = jnp.mean(boxes, axis=1)
            if masks is not None:
                masks = jnp.mean(masks, axis=1)
        boxes = jnp.clip(boxes[..., : self.num_slots, :], 0.0, 1.0)
        if boxes.shape[1] < self.num_slots:
            pad = self.num_slots - boxes.shape[1]
            boxes = jnp.pad(boxes, ((0, 0), (0, pad), (0, 0)))
            if masks is not None:
                masks = jnp.pad(masks, ((0, 0), (0, pad)))
        target_mask = jnp.ones(boxes.shape[:2], dtype=jnp.float32) if masks is None else masks
        prediction = jax.nn.sigmoid(self.box_head(rms_normalize(slots))).astype(jnp.float32)
        error = jnp.abs(prediction - boxes)
        denominator = jnp.maximum(jnp.sum(target_mask), 1.0) * boxes.shape[-1]
        return jnp.sum(error * target_mask[..., None]) / denominator

    @staticmethod
    def temporal_consistency_loss(temporal_slots: jax.Array) -> jax.Array:
        if temporal_slots.shape[1] < 2:
            return jnp.asarray(0.0, dtype=temporal_slots.dtype)
        normalized = rms_normalize(temporal_slots)
        return jnp.mean(jnp.square(normalized[:, 1:] - normalized[:, :-1]))
