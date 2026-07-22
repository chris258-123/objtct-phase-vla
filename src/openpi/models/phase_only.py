"""Phase-token conditioning adapter for controlled pi0/pi0.5 experiments."""

from __future__ import annotations

import flax.nnx as nnx
import jax
import jax.numpy as jnp


def _rms(values: jax.Array, epsilon: float = 1e-6) -> jax.Array:
    values = values.astype(jnp.float32)
    return values * jax.lax.rsqrt(jnp.mean(jnp.square(values), axis=-1, keepdims=True) + epsilon)


class PhaseOnlyAdapter(nnx.Module):
    """Let dense image tokens cross-attend to four semantic Phase tokens.

    The output projection is zero initialized, so a newly-created adapter is
    exactly an official pi0/pi0.5 model until it learns a phase residual.
    """

    def __init__(self, embedding_dim: int, *, phase_dim: int = 4, attention_dim: int = 256, rngs: nnx.Rngs):
        if min(embedding_dim, phase_dim, attention_dim) <= 0:
            raise ValueError("Phase-only dimensions must be positive")
        self.phase_score = nnx.Linear(1, attention_dim, rngs=rngs)
        self.phase_hidden = nnx.Linear(attention_dim, attention_dim, rngs=rngs)
        self.phase_bank = nnx.Param(jax.random.normal(rngs.params(), (phase_dim, attention_dim)) * 0.02)
        self.query = nnx.Linear(embedding_dim, attention_dim, rngs=rngs)
        self.key = nnx.Linear(attention_dim, attention_dim, rngs=rngs)
        self.value = nnx.Linear(attention_dim, attention_dim, rngs=rngs)
        self.output = nnx.Linear(attention_dim, embedding_dim, rngs=rngs)
        self.output.kernel.value = jnp.zeros_like(self.output.kernel.value)
        self.output.bias.value = jnp.zeros_like(self.output.bias.value)
        self.phase_dim = phase_dim
        self.attention_dim = attention_dim

    def __call__(self, dense_image_tokens: jax.Array, phase_probabilities: jax.Array) -> jax.Array:
        if dense_image_tokens.ndim != 3:
            raise ValueError(f"dense_image_tokens must be [batch,tokens,dim], got {dense_image_tokens.shape}")
        if phase_probabilities.shape != (dense_image_tokens.shape[0], self.phase_dim):
            raise ValueError(
                "phase_probabilities must be "
                f"[{dense_image_tokens.shape[0]},{self.phase_dim}], got {phase_probabilities.shape}"
            )
        probabilities = phase_probabilities.astype(jnp.float32)
        has_phase = jnp.any(jnp.abs(probabilities) > 0.0, axis=-1, keepdims=True)
        centered = jnp.where(has_phase, probabilities - 1.0 / self.phase_dim, 0.0)
        phase_tokens = centered[..., None] * self.phase_bank.value[None, ...]
        phase_tokens = phase_tokens + self.phase_score(centered[..., None])
        phase_tokens = phase_tokens + jax.nn.gelu(self.phase_hidden(_rms(phase_tokens)))
        query = self.query(_rms(dense_image_tokens))
        key = self.key(_rms(phase_tokens))
        value = self.value(_rms(phase_tokens))
        logits = jnp.einsum("btd,bpd->btp", query, key) / jnp.sqrt(self.attention_dim)
        attention = jax.nn.softmax(logits.astype(jnp.float32), axis=-1)
        context = jnp.einsum("btp,bpd->btd", attention, value)
        return self.output(_rms(context)).astype(dense_image_tokens.dtype)
