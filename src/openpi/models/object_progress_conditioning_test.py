import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from openpi.models.object_progress_conditioning import UnifiedObjectProgressConditioner


def _conditioner():
    return UnifiedObjectProgressConditioner(
        32,
        phase_dim=4,
        visual_dim=20,
        geometry_dim=8,
        num_slots=4,
        num_roles=3,
        attention_dim=12,
        residual_cap=0.05,
        rngs=nnx.Rngs(0),
    )


def _inputs():
    role = jax.nn.softmax(jax.random.normal(jax.random.key(5), (2, 3, 5)), axis=-1)
    mask = jnp.asarray([[True, True, True, False], [True, True, False, False]])
    return (
        jax.random.normal(jax.random.key(1), (2, 7, 32)),
        jax.nn.softmax(jax.random.normal(jax.random.key(2), (2, 4)), axis=-1),
        jax.random.normal(jax.random.key(3), (2, 4, 20)),
        jax.random.uniform(jax.random.key(4), (2, 4, 8)),
        role,
        mask,
    )


def test_zero_init_is_an_exact_prefix_bypass():
    output = _conditioner()(*_inputs())
    assert jnp.all(output.visual_residual == 0.0)


def test_padding_and_slot_permutation_do_not_change_outputs():
    conditioner = _conditioner()
    conditioner.visual_output.kernel.value = (
        jax.random.normal(jax.random.key(7), conditioner.visual_output.kernel.shape) * 1e-3
    )
    inputs = _inputs()
    expected = conditioner(*inputs)
    permutation = jnp.asarray([2, 0, 3, 1])
    permuted_role = jnp.concatenate((inputs[4][..., :4][..., permutation], inputs[4][..., 4:]), axis=-1)
    permuted = conditioner(
        inputs[0],
        inputs[1],
        inputs[2][:, permutation],
        inputs[3][:, permutation],
        permuted_role,
        inputs[5][:, permutation],
    )
    np.testing.assert_allclose(expected.visual_residual, permuted.visual_residual, rtol=0.0, atol=1e-6)

    visual = jnp.where(inputs[5][..., None], inputs[2], 100.0)
    geometry = jnp.where(inputs[5][..., None], inputs[3], -100.0)
    padded = conditioner(inputs[0], inputs[1], visual, geometry, inputs[4], inputs[5])
    np.testing.assert_array_equal(expected.visual_residual, padded.visual_residual)


def test_nonzero_outputs_respond_to_role_and_phase_inputs():
    conditioner = _conditioner()
    conditioner.visual_output.kernel.value = (
        jax.random.normal(jax.random.key(8), conditioner.visual_output.kernel.shape) * 1e-2
    )
    inputs = _inputs()
    original = conditioner(*inputs)

    changed_role = inputs[4].at[:, :, :4].set(inputs[4][:, :, :4][:, :, ::-1])
    role_perturbed = conditioner(inputs[0], inputs[1], inputs[2], inputs[3], changed_role, inputs[5])
    assert not jnp.allclose(original.visual_residual, role_perturbed.visual_residual)

    phase_perturbed = inputs[1].at[:, 0].add(0.5)
    phase_perturbed = phase_perturbed / jnp.sum(phase_perturbed, axis=-1, keepdims=True)
    changed = conditioner(inputs[0], phase_perturbed, inputs[2], inputs[3], inputs[4], inputs[5])
    assert not jnp.allclose(original.visual_residual, changed.visual_residual)
    assert jnp.max(jnp.abs(changed.visual_residual)) <= 0.05


def test_null_role_probability_gates_visual_conditioning_mass():
    conditioner = _conditioner()
    conditioner.visual_output.kernel.value = (
        jax.random.normal(jax.random.key(10), conditioner.visual_output.kernel.shape) * 1e-2
    )
    inputs = _inputs()
    real_only = jnp.zeros_like(inputs[4]).at[..., 0].set(1.0)
    low_real_mass = jnp.zeros_like(inputs[4]).at[..., 0].set(0.1).at[..., -1].set(0.9)
    null_only = jnp.zeros_like(inputs[4]).at[..., -1].set(1.0)

    full = conditioner(inputs[0], inputs[1], inputs[2], inputs[3], real_only, inputs[5])
    low = conditioner(inputs[0], inputs[1], inputs[2], inputs[3], low_real_mass, inputs[5])
    null = conditioner(inputs[0], inputs[1], inputs[2], inputs[3], null_only, inputs[5])

    assert jnp.max(jnp.abs(low.visual_residual)) < jnp.max(jnp.abs(full.visual_residual))
    np.testing.assert_array_equal(null.visual_residual, jnp.zeros_like(null.visual_residual))
    np.testing.assert_array_equal(null.role_attention, jnp.zeros_like(null.role_attention))


def test_bfloat16_residual_respects_hard_cap_after_cast():
    conditioner = _conditioner()
    conditioner.visual_output.kernel.value = jnp.zeros_like(conditioner.visual_output.kernel.value)
    conditioner.visual_output.bias.value = jnp.full_like(conditioner.visual_output.bias.value, 100.0)
    inputs = _inputs()
    output = conditioner(
        inputs[0].astype(jnp.bfloat16),
        *inputs[1:],
    )

    assert jnp.max(jnp.abs(output.visual_residual)) <= conditioner.residual_cap
