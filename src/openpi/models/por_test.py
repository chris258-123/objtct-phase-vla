import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from openpi.models.por import PorAdapter


def _inputs(batch_size=2, num_tokens=12, num_slots=6, embedding_dim=32):
    return (
        jax.random.normal(jax.random.key(1), (batch_size, num_tokens, embedding_dim)),
        jax.random.normal(jax.random.key(2), (batch_size, num_slots, 24)),
        jax.random.uniform(jax.random.key(3), (batch_size, num_slots, 8)),
        jax.nn.softmax(jax.random.normal(jax.random.key(4), (batch_size, num_slots)), axis=-1),
        jax.nn.softmax(jax.random.normal(jax.random.key(5), (batch_size, 4)), axis=-1),
        jnp.asarray([[True, True, True, True, False, False], [True, True, True, False, False, False]]),
    )


def _adapter():
    return PorAdapter(32, visual_dim=24, geometry_dim=8, phase_dim=4, attention_dim=16, rngs=nnx.Rngs(0))


def test_zero_init_is_exact_and_slot_permutation_invariant():
    adapter = _adapter()
    inputs = _inputs()
    output = adapter(*inputs)
    assert jnp.all(output.residual == 0.0)

    permutation = jnp.asarray([3, 0, 5, 2, 1, 4])
    permuted = adapter(
        inputs[0],
        inputs[1][:, permutation],
        inputs[2][:, permutation],
        inputs[3][:, permutation],
        inputs[4],
        inputs[5][:, permutation],
    )
    np.testing.assert_allclose(output.residual, permuted.residual, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(output.attention[:, :, permutation], permuted.attention, rtol=0.0, atol=1e-6)


def test_padding_values_do_not_affect_output():
    adapter = _adapter()
    adapter.output.kernel.value = jax.random.normal(jax.random.key(7), adapter.output.kernel.shape) * 1e-3
    inputs = _inputs()
    expected = adapter(*inputs)
    mask = inputs[5]
    visual = jnp.where(mask[..., None], inputs[1], 31.0)
    geometry = jnp.where(mask[..., None], inputs[2], -17.0)
    routing = jnp.where(mask, inputs[3], 0.75)
    actual = adapter(inputs[0], visual, geometry, routing, inputs[4], mask)
    np.testing.assert_array_equal(expected.residual, actual.residual)
    np.testing.assert_array_equal(expected.attention, actual.attention)


def test_nonzero_adapter_has_finite_nonzero_gradients():
    adapter = _adapter()
    adapter.output.kernel.value = jax.random.normal(jax.random.key(8), adapter.output.kernel.shape) * 1e-3
    inputs = _inputs()

    def loss_fn(module):
        return jnp.mean(jnp.square(module(*inputs).residual - 0.25))

    loss, gradients = nnx.value_and_grad(loss_fn)(adapter)
    leaves = jax.tree.leaves(gradients)
    assert jnp.isfinite(loss)
    assert all(jnp.all(jnp.isfinite(leaf)) for leaf in leaves)
    assert any(jnp.any(leaf != 0.0) for leaf in leaves)
