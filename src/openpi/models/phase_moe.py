"""Phase-routed residual experts for pi0/pi0.5 action flow prediction."""

from __future__ import annotations

from typing import NamedTuple

import flax.nnx as nnx
import jax
import jax.numpy as jnp


def _rms(values: jax.Array, epsilon: float = 1e-6) -> jax.Array:
    values = values.astype(jnp.float32)
    return values * jax.lax.rsqrt(jnp.mean(jnp.square(values), axis=-1, keepdims=True) + epsilon)


class PhaseMoEOutput(NamedTuple):
    residual: jax.Array
    phase_loss: jax.Array
    route_loss: jax.Array
    load_balance_loss: jax.Array
    route_entropy: jax.Array
    expert_usage: jax.Array
    phase_valid_fraction: jax.Array


class PhaseMoEActionAdapter(nnx.Module):
    """A parameter-efficient approximation of a phase-aware MoE action expert.

    Each Phase owns a fixed group of experts. A learned content router chooses
    within and across those groups, while the supplied Phase probabilities form
    a routing prior. Zero-initialized expert outputs preserve the base policy.
    """

    def __init__(
        self,
        embedding_dim: int,
        action_dim: int,
        *,
        phase_dim: int = 4,
        hidden_dim: int = 256,
        expert_dim: int = 128,
        experts_per_phase: int = 2,
        routing_epsilon: float = 1e-3,
        rngs: nnx.Rngs,
    ):
        if min(embedding_dim, action_dim, phase_dim, hidden_dim, expert_dim, experts_per_phase) <= 0:
            raise ValueError("Phase-MoE dimensions must be positive")
        if not 0.0 < routing_epsilon < 1.0:
            raise ValueError("routing_epsilon must be in (0, 1)")
        self.phase_dim = phase_dim
        self.num_experts = phase_dim * experts_per_phase
        self.routing_epsilon = routing_epsilon
        self.shared = nnx.Linear(embedding_dim, hidden_dim, rngs=rngs)
        self.router = nnx.Linear(hidden_dim + phase_dim, self.num_experts, rngs=rngs)
        self.phase_head = nnx.Linear(hidden_dim, phase_dim, rngs=rngs)

        hidden_scale = hidden_dim**-0.5
        self.expert_hidden_kernel = nnx.Param(
            jax.random.normal(rngs.params(), (self.num_experts, hidden_dim, expert_dim)) * hidden_scale
        )
        self.expert_hidden_bias = nnx.Param(jnp.zeros((self.num_experts, expert_dim), dtype=jnp.float32))
        self.expert_output_kernel = nnx.Param(jnp.zeros((self.num_experts, expert_dim, action_dim), dtype=jnp.float32))
        self.expert_output_bias = nnx.Param(jnp.zeros((self.num_experts, action_dim), dtype=jnp.float32))

        phase_to_expert = jnp.zeros((phase_dim, self.num_experts), dtype=jnp.float32)
        for phase in range(phase_dim):
            start = phase * experts_per_phase
            phase_to_expert = phase_to_expert.at[phase, start : start + experts_per_phase].set(
                1.0 / experts_per_phase
            )
        self.phase_to_expert = nnx.Variable(phase_to_expert)

    def _normalize_phase(self, probabilities: jax.Array) -> jax.Array:
        probabilities = jnp.maximum(probabilities.astype(jnp.float32), 0.0)
        total = jnp.sum(probabilities, axis=-1, keepdims=True)
        uniform = jnp.full_like(probabilities, 1.0 / self.phase_dim)
        return jnp.where(total > 0.0, probabilities / jnp.maximum(total, 1e-8), uniform)

    def __call__(self, action_tokens: jax.Array, phase_probabilities: jax.Array) -> PhaseMoEOutput:
        if action_tokens.ndim != 3:
            raise ValueError(f"action_tokens must be [batch,horizon,dim], got {action_tokens.shape}")
        if phase_probabilities.shape != (action_tokens.shape[0], self.phase_dim):
            raise ValueError(
                f"phase_probabilities must be [{action_tokens.shape[0]},{self.phase_dim}], "
                f"got {phase_probabilities.shape}"
            )

        phase = self._normalize_phase(phase_probabilities)
        phase_valid = (jnp.max(phase, axis=-1) - jnp.min(phase, axis=-1) > 1e-6).astype(jnp.float32)
        shared = jax.nn.gelu(self.shared(_rms(action_tokens)))
        expert_hidden = jnp.einsum("bth,ehd->bted", shared, self.expert_hidden_kernel.value)
        expert_hidden = jax.nn.gelu(expert_hidden + self.expert_hidden_bias.value[None, None, :, :])
        expert_outputs = jnp.einsum("bted,eda->btea", expert_hidden, self.expert_output_kernel.value)
        expert_outputs = expert_outputs + self.expert_output_bias.value[None, None, :, :]

        phase_tokens = jnp.broadcast_to(phase[:, None, :], (*shared.shape[:2], self.phase_dim))
        router_logits = self.router(jnp.concatenate([shared, phase_tokens], axis=-1)).astype(jnp.float32)
        router_probabilities = jax.nn.softmax(router_logits, axis=-1)
        phase_prior = jnp.einsum("bp,pe->be", phase, self.phase_to_expert.value)
        phase_prior = (1.0 - self.routing_epsilon) * phase_prior + self.routing_epsilon / self.num_experts
        phase_prior_tokens = phase_prior[:, None, :]
        routing = router_probabilities * phase_prior_tokens
        routing = routing / jnp.sum(routing, axis=-1, keepdims=True)
        residual = jnp.einsum("bte,btea->bta", routing, expert_outputs).astype(action_tokens.dtype)

        log_router = jax.nn.log_softmax(router_logits, axis=-1)
        route_loss_per_token = -jnp.sum(phase_prior_tokens * log_router, axis=-1)
        route_weights = jnp.broadcast_to(phase_valid[:, None], route_loss_per_token.shape)
        route_loss = jnp.sum(route_loss_per_token * route_weights) / jnp.maximum(jnp.sum(route_weights), 1.0)
        phase_logits = self.phase_head(jnp.mean(shared, axis=1)).astype(jnp.float32)
        phase_loss_per_sample = -jnp.sum(phase * jax.nn.log_softmax(phase_logits, axis=-1), axis=-1)
        phase_loss = jnp.sum(phase_loss_per_sample * phase_valid) / jnp.maximum(jnp.sum(phase_valid), 1.0)
        usage = jnp.mean(router_probabilities, axis=(0, 1))
        uniform_usage = jnp.full_like(usage, 1.0 / self.num_experts)
        load_balance_loss = jnp.sum(usage * (jnp.log(usage + 1e-8) - jnp.log(uniform_usage)))
        route_entropy = -jnp.mean(jnp.sum(routing * jnp.log(routing + 1e-8), axis=-1))
        return PhaseMoEOutput(
            residual,
            phase_loss,
            route_loss,
            load_balance_loss,
            route_entropy,
            usage,
            jnp.mean(phase_valid),
        )
