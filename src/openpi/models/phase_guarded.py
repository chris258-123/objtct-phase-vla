"""Guarded Phase-conditioned residual for a fully frozen pi0/pi0.5 policy."""

from __future__ import annotations

from typing import NamedTuple

import flax.nnx as nnx
import jax
import jax.numpy as jnp


def _rms_normalize(values: jax.Array, epsilon: float = 1e-6) -> jax.Array:
    values = values.astype(jnp.float32)
    scale = jax.lax.rsqrt(jnp.mean(jnp.square(values), axis=-1, keepdims=True) + epsilon)
    return values * scale


class PhaseGuardedOutput(NamedTuple):
    residual: jax.Array
    raw_residual: jax.Array
    phase_probabilities: jax.Array


class PhaseGuardedActionAdapter(nnx.Module):
    """Small fixed-mixture Phase experts with no gradient path into the base policy.

    The four supplied Phase probabilities are the mixture weights. There is no
    learned router. The expert output projection is initialized to exactly zero,
    and the final residual is bounded elementwise before being added to the
    frozen baseline flow.
    """

    def __init__(
        self,
        embedding_dim: int,
        action_dim: int,
        *,
        phase_dim: int = 4,
        hidden_dim: int = 128,
        expert_dim: int = 64,
        residual_cap: float = 0.1,
        rngs: nnx.Rngs,
    ):
        if min(embedding_dim, action_dim, phase_dim, hidden_dim, expert_dim) <= 0:
            raise ValueError("Phase-guarded dimensions must be positive")
        if residual_cap <= 0.0:
            raise ValueError("residual_cap must be positive")

        self.phase_dim = phase_dim
        self.residual_cap = residual_cap
        self.shared = nnx.Linear(embedding_dim, hidden_dim, rngs=rngs)

        hidden_scale = hidden_dim**-0.5
        self.expert_hidden_kernel = nnx.Param(
            jax.random.normal(rngs.params(), (phase_dim, hidden_dim, expert_dim)) * hidden_scale
        )
        self.expert_hidden_bias = nnx.Param(jnp.zeros((phase_dim, expert_dim), dtype=jnp.float32))
        self.expert_output_kernel = nnx.Param(jnp.zeros((phase_dim, expert_dim, action_dim), dtype=jnp.float32))
        self.expert_output_bias = nnx.Param(jnp.zeros((phase_dim, action_dim), dtype=jnp.float32))

    def _normalize_phase(self, probabilities: jax.Array) -> jax.Array:
        probabilities = jnp.maximum(probabilities.astype(jnp.float32), 0.0)
        total = jnp.sum(probabilities, axis=-1, keepdims=True)
        uniform = jnp.full_like(probabilities, 1.0 / self.phase_dim)
        return jnp.where(total > 0.0, probabilities / jnp.maximum(total, 1e-8), uniform)

    def __call__(self, action_tokens: jax.Array, phase_probabilities: jax.Array) -> PhaseGuardedOutput:
        if action_tokens.ndim != 3:
            raise ValueError(f"action_tokens must be [batch,horizon,dim], got {action_tokens.shape}")
        if phase_probabilities.shape != (action_tokens.shape[0], self.phase_dim):
            raise ValueError(
                f"phase_probabilities must be [{action_tokens.shape[0]},{self.phase_dim}], "
                f"got {phase_probabilities.shape}"
            )

        phase = self._normalize_phase(phase_probabilities)
        frozen_tokens = jax.lax.stop_gradient(action_tokens)
        shared = jax.nn.gelu(self.shared(_rms_normalize(frozen_tokens)))
        expert_hidden = jnp.einsum("bth,phe->btpe", shared, self.expert_hidden_kernel.value)
        expert_hidden = jax.nn.gelu(expert_hidden + self.expert_hidden_bias.value[None, None, :, :])
        expert_outputs = jnp.einsum("btpe,pea->btpa", expert_hidden, self.expert_output_kernel.value)
        expert_outputs = expert_outputs + self.expert_output_bias.value[None, None, :, :]
        raw_residual = jnp.einsum("bp,btpa->bta", phase, expert_outputs)
        residual = self.residual_cap * jnp.tanh(raw_residual.astype(jnp.float32) / self.residual_cap)
        return PhaseGuardedOutput(residual.astype(action_tokens.dtype), raw_residual, phase)
