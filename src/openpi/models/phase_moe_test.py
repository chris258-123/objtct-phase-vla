import flax.nnx as nnx
import jax
import jax.numpy as jnp

from openpi.models.phase_moe import PhaseMoEActionAdapter


def test_zero_initialized_adapter_is_exactly_zero():
    adapter = PhaseMoEActionAdapter(32, 7, hidden_dim=16, expert_dim=8, rngs=nnx.Rngs(0))
    tokens = jax.random.normal(jax.random.key(1), (2, 5, 32))
    phase = jax.nn.one_hot(jnp.asarray([0, 3]), 4)
    output = adapter(tokens, phase)
    assert jnp.array_equal(output.residual, jnp.zeros_like(output.residual))
    assert all(bool(jnp.isfinite(value)) for value in output[1:5])


def test_phase_groups_change_nonzero_expert_residuals():
    adapter = PhaseMoEActionAdapter(32, 7, hidden_dim=16, expert_dim=8, rngs=nnx.Rngs(0))
    adapter.expert_output_bias.value = jnp.arange(adapter.num_experts * 7, dtype=jnp.float32).reshape(
        adapter.num_experts, 7
    )
    tokens = jax.random.normal(jax.random.key(1), (2, 5, 32))
    approach = jax.nn.one_hot(jnp.asarray([0, 0]), 4)
    complete = jax.nn.one_hot(jnp.asarray([3, 3]), 4)
    assert not jnp.array_equal(adapter(tokens, approach).residual, adapter(tokens, complete).residual)


def test_zero_phase_is_uniform_no_phase_control():
    adapter = PhaseMoEActionAdapter(32, 7, hidden_dim=16, expert_dim=8, rngs=nnx.Rngs(0))
    tokens = jax.random.normal(jax.random.key(1), (2, 5, 32))
    zero = jnp.zeros((2, 4), dtype=jnp.float32)
    uniform = jnp.full((2, 4), 0.25, dtype=jnp.float32)
    zero_output = adapter(tokens, zero)
    uniform_output = adapter(tokens, uniform)
    assert jnp.array_equal(zero_output.residual, uniform_output.residual)
    assert jnp.array_equal(zero_output.expert_usage, uniform_output.expert_usage)
    assert uniform_output.phase_loss == 0.0
    assert uniform_output.route_loss == 0.0
    assert uniform_output.phase_valid_fraction == 0.0
