import flax.nnx as nnx
import jax
import jax.numpy as jnp

from openpi.models.phase_only import PhaseOnlyAdapter


def test_zero_and_uniform_are_exactly_equivalent_after_centering():
    adapter = PhaseOnlyAdapter(32, phase_dim=4, attention_dim=16, rngs=nnx.Rngs(0))
    adapter.output.kernel.value = jax.random.normal(jax.random.key(1), adapter.output.kernel.shape) * 1e-3
    tokens = jax.random.normal(jax.random.key(2), (2, 5, 32))
    zero = jnp.zeros((2, 4), dtype=jnp.float32)
    uniform = jnp.full((2, 4), 0.25, dtype=jnp.float32)
    assert jnp.array_equal(adapter(tokens, zero), adapter(tokens, uniform))


def test_aligned_phase_vectors_can_change_the_residual():
    adapter = PhaseOnlyAdapter(32, phase_dim=4, attention_dim=16, rngs=nnx.Rngs(0))
    adapter.output.kernel.value = jax.random.normal(jax.random.key(1), adapter.output.kernel.shape) * 1e-3
    tokens = jax.random.normal(jax.random.key(2), (2, 5, 32))
    approach = jnp.asarray([[1.0, 0.0, 0.0, 0.0]] * 2)
    manipulate = jnp.asarray([[0.0, 0.0, 1.0, 0.0]] * 2)
    assert not jnp.array_equal(adapter(tokens, approach), adapter(tokens, manipulate))
