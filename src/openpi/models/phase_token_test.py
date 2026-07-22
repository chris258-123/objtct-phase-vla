import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from openpi.models.phase_token import PhaseTokenAdapter


def test_zero_init_is_exact_bypass_for_nonuniform_phase():
    adapter = PhaseTokenAdapter(64, rank=8, rngs=nnx.Rngs(0))
    tokens = jax.random.normal(jax.random.key(1), (2, 10, 64))
    phase = jnp.asarray([[1.0, 0.0, 0.0, 0.0], [0.1, 0.2, 0.6, 0.1]])
    np.testing.assert_array_equal(adapter(tokens, phase).residual, jnp.zeros_like(tokens))


def test_uniform_phase_remains_exact_bypass_after_training():
    adapter = PhaseTokenAdapter(64, rank=8, residual_cap=0.02, rngs=nnx.Rngs(0))
    adapter.up_kernel.value = jax.random.normal(jax.random.key(2), adapter.up_kernel.value.shape)
    tokens = jax.random.normal(jax.random.key(3), (2, 10, 64))
    uniform = jnp.full((2, 4), 0.25)
    one_hot = jnp.asarray([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    np.testing.assert_array_equal(adapter(tokens, uniform).residual, jnp.zeros_like(tokens))
    confident = adapter(tokens, one_hot).residual
    assert np.any(np.asarray(confident) != 0.0)
    assert float(jnp.max(jnp.abs(confident))) <= 0.020001
