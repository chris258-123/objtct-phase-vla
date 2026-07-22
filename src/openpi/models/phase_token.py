"""Low-disturbance Phase modulation for a frozen pi0/pi0.5 action expert."""

from __future__ import annotations

from typing import NamedTuple

import flax.nnx as nnx
import jax
import jax.numpy as jnp


def _rms_normalize(values: jax.Array, epsilon: float = 1e-6) -> jax.Array:
    values = values.astype(jnp.float32)
    scale = jax.lax.rsqrt(jnp.mean(jnp.square(values), axis=-1, keepdims=True) + epsilon)
    return values * scale


class PhaseTokenOutput(NamedTuple):
    residual: jax.Array
    raw_residual: jax.Array
    phase_probabilities: jax.Array


class PhaseTokenAdapter(nnx.Module):
    """Centered low-rank FiLM on action tokens.

    Uniform Phase is an exact bypass by construction, even after training. Soft
    predictions are centered around uniform before producing a scale and shift,
    so uncertain predictions also produce a naturally smaller intervention.
    """

    def __init__(
        self,
        embedding_dim: int,
        *,
        phase_dim: int = 4,
        rank: int = 32,
        residual_cap: float = 0.02,
        rngs: nnx.Rngs,
    ):
        if min(embedding_dim, phase_dim, rank) <= 0:
            raise ValueError("Phase-token dimensions must be positive")
        if residual_cap <= 0.0:
            raise ValueError("residual_cap must be positive")

        self.phase_dim = phase_dim
        self.residual_cap = residual_cap
        self.down_kernel = nnx.Param(
            jax.random.normal(rngs.params(), (embedding_dim, rank)) * embedding_dim**-0.5
        )
        self.phase_scale_kernel = nnx.Param(
            jax.random.normal(rngs.params(), (phase_dim, rank)) * phase_dim**-0.5
        )
        self.phase_shift_kernel = nnx.Param(
            jax.random.normal(rngs.params(), (phase_dim, rank)) * phase_dim**-0.5
        )
        # Exact zero initialization preserves the pretrained policy at step 0.
        self.up_kernel = nnx.Param(jnp.zeros((rank, embedding_dim), dtype=jnp.float32))

    def _normalize_phase(self, probabilities: jax.Array) -> jax.Array:
        probabilities = jnp.maximum(probabilities.astype(jnp.float32), 0.0)
        total = jnp.sum(probabilities, axis=-1, keepdims=True)
        uniform = jnp.full_like(probabilities, 1.0 / self.phase_dim)
        return jnp.where(total > 0.0, probabilities / jnp.maximum(total, 1e-8), uniform)

    def __call__(self, action_tokens: jax.Array, phase_probabilities: jax.Array) -> PhaseTokenOutput:
        if action_tokens.ndim != 3:
            raise ValueError(f"action_tokens must be [batch,horizon,dim], got {action_tokens.shape}")
        if phase_probabilities.shape != (action_tokens.shape[0], self.phase_dim):
            raise ValueError(
                f"phase_probabilities must be [{action_tokens.shape[0]},{self.phase_dim}], "
                f"got {phase_probabilities.shape}"
            )

        phase = self._normalize_phase(phase_probabilities)
        centered_phase = phase - (1.0 / self.phase_dim)
        frozen_tokens = jax.lax.stop_gradient(action_tokens)
        token_hidden = jnp.einsum("btd,dr->btr", _rms_normalize(frozen_tokens), self.down_kernel.value)
        scale = jnp.einsum("bp,pr->br", centered_phase, self.phase_scale_kernel.value)
        shift = jnp.einsum("bp,pr->br", centered_phase, self.phase_shift_kernel.value)
        modulated = jax.nn.gelu(token_hidden * scale[:, None, :] + shift[:, None, :])
        raw_residual = jnp.einsum("btr,rd->btd", modulated, self.up_kernel.value)
        residual = self.residual_cap * jnp.tanh(raw_residual.astype(jnp.float32) / self.residual_cap)
        return PhaseTokenOutput(residual.astype(action_tokens.dtype), raw_residual, phase)
