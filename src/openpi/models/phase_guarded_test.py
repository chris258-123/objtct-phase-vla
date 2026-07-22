import flax.nnx as nnx
import jax
import jax.numpy as jnp

from openpi.models.phase_guarded import PhaseGuardedActionAdapter


def _adapter() -> PhaseGuardedActionAdapter:
    return PhaseGuardedActionAdapter(
        32,
        7,
        hidden_dim=16,
        expert_dim=8,
        residual_cap=0.1,
        rngs=nnx.Rngs(0),
    )


def test_zero_initialized_adapter_is_exactly_zero():
    adapter = _adapter()
    tokens = jax.random.normal(jax.random.key(1), (2, 5, 32))
    phase = jax.nn.one_hot(jnp.asarray([0, 3]), 4)
    output = adapter(tokens, phase)
    assert jnp.array_equal(output.residual, jnp.zeros_like(output.residual))
    assert jnp.array_equal(output.raw_residual, jnp.zeros_like(output.raw_residual))


def test_action_tokens_are_stop_gradient_inputs():
    adapter = _adapter()
    adapter.expert_output_kernel.value = jax.random.normal(
        jax.random.key(2), adapter.expert_output_kernel.value.shape
    )
    tokens = jax.random.normal(jax.random.key(3), (2, 5, 32))
    phase = jax.nn.one_hot(jnp.asarray([1, 2]), 4)
    token_gradient = jax.grad(lambda value: jnp.sum(adapter(value, phase).residual))(tokens)
    assert jnp.array_equal(token_gradient, jnp.zeros_like(token_gradient))


def test_residual_is_strictly_bounded():
    adapter = _adapter()
    adapter.expert_output_bias.value = jnp.full_like(adapter.expert_output_bias.value, 1e6)
    tokens = jnp.ones((2, 5, 32), dtype=jnp.float32)
    phase = jnp.full((2, 4), 0.25, dtype=jnp.float32)
    residual = adapter(tokens, phase).residual
    assert jnp.all(jnp.abs(residual) <= adapter.residual_cap)


def test_phase_probabilities_change_the_residual():
    adapter = _adapter()
    adapter.expert_output_bias.value = jnp.arange(4 * 7, dtype=jnp.float32).reshape(4, 7) / 100.0
    tokens = jax.random.normal(jax.random.key(4), (2, 5, 32))
    approach = jax.nn.one_hot(jnp.asarray([0, 0]), 4)
    complete = jax.nn.one_hot(jnp.asarray([3, 3]), 4)
    assert not jnp.array_equal(adapter(tokens, approach).residual, adapter(tokens, complete).residual)


def test_zero_phase_is_uniform_control():
    adapter = _adapter()
    adapter.expert_output_bias.value = jnp.arange(4 * 7, dtype=jnp.float32).reshape(4, 7) / 100.0
    tokens = jax.random.normal(jax.random.key(5), (2, 5, 32))
    zero = jnp.zeros((2, 4), dtype=jnp.float32)
    uniform = jnp.full((2, 4), 0.25, dtype=jnp.float32)
    zero_output = adapter(tokens, zero)
    uniform_output = adapter(tokens, uniform)
    assert jnp.array_equal(zero_output.residual, uniform_output.residual)
