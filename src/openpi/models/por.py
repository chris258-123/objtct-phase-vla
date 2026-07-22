"""Phase-conditioned proposal Router adapter for pi0.5 image tokens."""

from __future__ import annotations

import math

from flax import struct
import flax.nnx as nnx
import jax
import jax.numpy as jnp


@struct.dataclass
class PorOutput:
    residual: jax.Array
    attention: jax.Array
    slots: jax.Array


def rms_normalize(values: jax.Array, epsilon: float = 1e-6) -> jax.Array:
    values = values.astype(jnp.float32)
    return values * jax.lax.rsqrt(jnp.mean(jnp.square(values), axis=-1, keepdims=True) + epsilon)


class PorAdapter(nnx.Module):
    """Lets existing dense image tokens query a routed, unordered proposal set."""

    def __init__(
        self,
        embedding_dim: int,
        *,
        visual_dim: int = 2048,
        geometry_dim: int = 8,
        phase_dim: int = 4,
        attention_dim: int = 256,
        rngs: nnx.Rngs,
    ):
        if min(embedding_dim, visual_dim, geometry_dim, phase_dim, attention_dim) <= 0:
            raise ValueError("POR dimensions must be positive")
        slot_input_dim = visual_dim + geometry_dim + 1 + phase_dim
        self.slot_input = nnx.Linear(slot_input_dim, attention_dim, rngs=rngs)
        self.slot_hidden = nnx.Linear(attention_dim, attention_dim, rngs=rngs)
        self.query = nnx.Linear(embedding_dim, attention_dim, rngs=rngs)
        self.key = nnx.Linear(attention_dim, attention_dim, rngs=rngs)
        self.value = nnx.Linear(attention_dim, attention_dim, rngs=rngs)
        self.output = nnx.Linear(attention_dim, embedding_dim, rngs=rngs)
        self.output.kernel.value = jnp.zeros_like(self.output.kernel.value)
        self.output.bias.value = jnp.zeros_like(self.output.bias.value)
        self.visual_dim = visual_dim
        self.geometry_dim = geometry_dim
        self.phase_dim = phase_dim
        self.attention_dim = attention_dim

    def __call__(
        self,
        dense_image_tokens: jax.Array,
        visual_slots: jax.Array,
        geometry: jax.Array,
        router_probabilities: jax.Array,
        phase_probabilities: jax.Array,
        proposal_mask: jax.Array,
    ) -> PorOutput:
        batch_size, num_slots = proposal_mask.shape
        expected = {
            "visual_slots": (batch_size, num_slots, self.visual_dim),
            "geometry": (batch_size, num_slots, self.geometry_dim),
            "router_probabilities": (batch_size, num_slots),
            "phase_probabilities": (batch_size, self.phase_dim),
        }
        actual = {
            "visual_slots": visual_slots.shape,
            "geometry": geometry.shape,
            "router_probabilities": router_probabilities.shape,
            "phase_probabilities": phase_probabilities.shape,
        }
        mismatched = [name for name in expected if actual[name] != expected[name]]
        if dense_image_tokens.shape[0] != batch_size:
            mismatched.append("dense_image_tokens")
        if mismatched:
            details = ", ".join(f"{name}={actual.get(name, dense_image_tokens.shape)}" for name in mismatched)
            raise ValueError(f"POR input shape mismatch: {details}")

        mask = proposal_mask.astype(jnp.bool_)
        phase = jnp.broadcast_to(phase_probabilities[:, None, :], (batch_size, num_slots, self.phase_dim))
        slot_inputs = jnp.concatenate(
            [
                rms_normalize(visual_slots),
                geometry.astype(jnp.float32),
                router_probabilities.astype(jnp.float32)[..., None],
                phase.astype(jnp.float32),
            ],
            axis=-1,
        )
        # Mask before every learned projection so arbitrary padding values cannot
        # leak through biases, overflow, or affect gradients.
        slot_inputs = jnp.where(mask[..., None], slot_inputs, 0.0)
        slots = jax.nn.gelu(self.slot_input(slot_inputs))
        slots = slots + jax.nn.gelu(self.slot_hidden(rms_normalize(slots)))
        slots = jnp.where(mask[..., None], slots, 0.0)

        queries = self.query(rms_normalize(dense_image_tokens))
        keys = self.key(rms_normalize(slots))
        values = self.value(rms_normalize(slots))
        logits = jnp.einsum("btd,bsd->bts", queries, keys) / math.sqrt(self.attention_dim)
        routing_bias = jnp.log(jnp.maximum(router_probabilities.astype(jnp.float32), 1e-6))
        logits = jnp.where(mask[:, None, :], logits + routing_bias[:, None, :], -1e30)
        attention = jax.nn.softmax(logits.astype(jnp.float32), axis=-1)
        attention = jnp.where(mask[:, None, :], attention, 0.0)
        attention /= jnp.maximum(jnp.sum(attention, axis=-1, keepdims=True), 1e-6)
        context = jnp.einsum("bts,bsd->btd", attention, values)
        residual = self.output(rms_normalize(context)).astype(dense_image_tokens.dtype)
        return PorOutput(residual=residual, attention=attention, slots=slots)
