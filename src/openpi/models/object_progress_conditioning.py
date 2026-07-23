"""Unified object-routed visual and recurrent-belief action conditioning."""

from __future__ import annotations

import math
from typing import NamedTuple

import flax.nnx as nnx
import jax
import jax.numpy as jnp


class ObjectProgressConditioningOutput(NamedTuple):
    visual_residual: jax.Array
    adarms_delta: jax.Array
    role_tokens: jax.Array
    role_attention: jax.Array


def rms_normalize(values: jax.Array, epsilon: float = 1e-6) -> jax.Array:
    values = values.astype(jnp.float32)
    return values * jax.lax.rsqrt(jnp.mean(jnp.square(values), axis=-1, keepdims=True) + epsilon)


class UnifiedObjectProgressConditioner(nnx.Module):
    """Inject one causal progress belief through both pi0.5 conditioning paths."""

    def __init__(
        self,
        embedding_dim: int,
        condition_dim: int,
        *,
        belief_dim: int = 256,
        visual_dim: int = 2048,
        geometry_dim: int = 8,
        num_slots: int = 16,
        num_roles: int = 3,
        attention_dim: int = 256,
        adarms_hidden_dim: int = 256,
        adarms_delta_cap: float = 0.1,
        rngs: nnx.Rngs,
    ) -> None:
        dimensions = (
            embedding_dim,
            condition_dim,
            belief_dim,
            visual_dim,
            geometry_dim,
            num_slots,
            num_roles,
            attention_dim,
            adarms_hidden_dim,
        )
        if min(dimensions) <= 0:
            raise ValueError("Object-progress conditioning dimensions must be positive")
        if adarms_delta_cap <= 0.0:
            raise ValueError("adarms_delta_cap must be positive")

        self.slot_input = nnx.Linear(visual_dim + geometry_dim, attention_dim, rngs=rngs)
        self.slot_hidden = nnx.Linear(attention_dim, attention_dim, rngs=rngs)
        self.role_embedding = nnx.Param(
            jax.random.normal(rngs.params(), (num_roles, attention_dim), dtype=jnp.float32) * 0.02
        )
        self.query = nnx.Linear(embedding_dim, attention_dim, rngs=rngs)
        self.key = nnx.Linear(attention_dim, attention_dim, rngs=rngs)
        self.value = nnx.Linear(attention_dim, attention_dim, rngs=rngs)
        self.visual_output = nnx.Linear(attention_dim, embedding_dim, rngs=rngs)
        self.visual_output.kernel.value = jnp.zeros_like(self.visual_output.kernel.value)
        self.visual_output.bias.value = jnp.zeros_like(self.visual_output.bias.value)

        self.belief_hidden = nnx.Linear(belief_dim, adarms_hidden_dim, rngs=rngs)
        self.belief_output = nnx.Linear(adarms_hidden_dim, condition_dim, rngs=rngs)
        self.belief_output.kernel.value = jnp.zeros_like(self.belief_output.kernel.value)
        self.belief_output.bias.value = jnp.zeros_like(self.belief_output.bias.value)

        self.embedding_dim = embedding_dim
        self.condition_dim = condition_dim
        self.belief_dim = belief_dim
        self.visual_dim = visual_dim
        self.geometry_dim = geometry_dim
        self.num_slots = num_slots
        self.num_roles = num_roles
        self.attention_dim = attention_dim
        self.adarms_delta_cap = adarms_delta_cap

    def __call__(
        self,
        dense_image_tokens: jax.Array,
        belief: jax.Array,
        visual_slots: jax.Array,
        geometry: jax.Array,
        role_probabilities: jax.Array,
        slot_mask: jax.Array,
    ) -> ObjectProgressConditioningOutput:
        batch_size = dense_image_tokens.shape[0]
        expected = {
            "dense_image_tokens": (batch_size, dense_image_tokens.shape[1], self.embedding_dim),
            "belief": (batch_size, self.belief_dim),
            "visual_slots": (batch_size, self.num_slots, self.visual_dim),
            "geometry": (batch_size, self.num_slots, self.geometry_dim),
            "role_probabilities": (batch_size, self.num_roles, self.num_slots + 1),
            "slot_mask": (batch_size, self.num_slots),
        }
        actual = {
            "dense_image_tokens": dense_image_tokens.shape,
            "belief": belief.shape,
            "visual_slots": visual_slots.shape,
            "geometry": geometry.shape,
            "role_probabilities": role_probabilities.shape,
            "slot_mask": slot_mask.shape,
        }
        mismatched = [name for name in expected if actual[name] != expected[name]]
        if mismatched:
            details = ", ".join(f"{name}={actual[name]} expected={expected[name]}" for name in mismatched)
            raise ValueError(f"Object-progress input shape mismatch: {details}")

        mask = slot_mask.astype(jnp.bool_)
        slot_input = jnp.concatenate((rms_normalize(visual_slots), geometry.astype(jnp.float32)), axis=-1)
        slot_input = jnp.where(mask[..., None], slot_input, 0.0)
        slot_tokens = jax.nn.gelu(self.slot_input(slot_input))
        slot_tokens = slot_tokens + jax.nn.gelu(self.slot_hidden(rms_normalize(slot_tokens)))
        slot_tokens = jnp.where(mask[..., None], slot_tokens, 0.0)

        probabilities = jnp.maximum(role_probabilities.astype(jnp.float32), 0.0)
        probabilities /= jnp.maximum(jnp.sum(probabilities, axis=-1, keepdims=True), 1e-8)
        real_probabilities = probabilities[..., : self.num_slots] * mask[:, None, :]
        role_mass = jnp.sum(real_probabilities, axis=-1, keepdims=True)
        normalized_real = real_probabilities / jnp.maximum(role_mass, 1e-8)
        role_tokens = jnp.einsum("brs,bsd->brd", normalized_real, slot_tokens)
        role_content = role_tokens + self.role_embedding.value[None]
        role_valid = role_mass[..., 0] > 1e-6
        queries = self.query(rms_normalize(dense_image_tokens))
        keys = self.key(rms_normalize(role_content))
        values = self.value(rms_normalize(role_content)) * role_mass
        logits = jnp.einsum("btd,brd->btr", queries, keys) / math.sqrt(self.attention_dim)
        logits = logits + jnp.log(jnp.maximum(role_mass[..., 0], 1e-8))[:, None, :]
        logits = jnp.where(role_valid[:, None, :], logits, -1e30)
        attention = jax.nn.softmax(logits.astype(jnp.float32), axis=-1)
        attention = jnp.where(role_valid[:, None, :], attention, 0.0)
        attention /= jnp.maximum(jnp.sum(attention, axis=-1, keepdims=True), 1e-8)
        context = jnp.einsum("btr,brd->btd", attention, values)
        attended_role_mass = jnp.einsum("btr,br->bt", attention, role_mass[..., 0])[..., None]
        visual_residual = self.visual_output(rms_normalize(context)) * attended_role_mass
        visual_residual = visual_residual.astype(dense_image_tokens.dtype)

        belief_hidden = jax.nn.gelu(self.belief_hidden(belief.astype(jnp.float32)))
        raw_delta = self.belief_output(belief_hidden)
        adarms_delta = self.adarms_delta_cap * jnp.tanh(raw_delta / self.adarms_delta_cap)
        return ObjectProgressConditioningOutput(
            visual_residual=visual_residual,
            adarms_delta=adarms_delta,
            role_tokens=role_content * role_mass,
            role_attention=attention,
        )
