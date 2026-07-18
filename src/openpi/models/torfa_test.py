from flax import nnx
import jax
import jax.numpy as jnp

from openpi.models.torfa import TorfaPrefix
from openpi.models.torfa import rms_normalize


def test_torfa_temporal_jit_grad_and_label_independence():
    module = TorfaPrefix(32, num_slots=8, num_relations=8, rngs=nnx.Rngs(0))
    visual = jax.random.normal(jax.random.key(1), (2, 3, 20, 32))
    language = jax.random.normal(jax.random.key(2), (2, 12, 32))
    language_mask = jnp.ones((2, 12), dtype=jnp.bool_)
    boxes = jnp.full((2, 3, 2, 8, 4), 0.25)
    masks = jnp.ones((2, 3, 2, 8), dtype=jnp.bool_)
    out = module(visual, language, language_mask, object_boxes=boxes, object_masks=masks)
    assert out.structured.shape == (2, 16, 32)
    assert out.temporal_slots.shape == (2, 3, 8, 32)
    assert jnp.all(out.residual == 0)
    assert float(module.residual_gate.value) == 0.0
    no_labels = module(visual, language, language_mask)
    assert jnp.array_equal(out.structured, no_labels.structured)
    scaled = module(visual * 17.0, language * 17.0, language_mask)
    assert jnp.allclose(out.structured, scaled.structured, rtol=2e-3, atol=2e-3)
    assert jnp.allclose(jnp.sqrt(jnp.mean(rms_normalize(visual) ** 2, axis=-1)), jnp.sqrt(32.0), atol=1e-3)
    module.residual_gate.value = jnp.asarray(1.0, dtype=jnp.float32)
    gated = module(visual, language, language_mask)
    assert jnp.all(jnp.isfinite(gated.residual))
    module.residual_gate.value = jnp.asarray(0.01, dtype=jnp.float32)
    assert jnp.allclose(module.gate_value(), jnp.tanh(jnp.asarray(1.0)), atol=1e-6)
    jitted = jax.jit(lambda x: module(x, language, language_mask).structured)(visual)
    assert jnp.all(jnp.isfinite(jitted))

    def loss_fn(model, x):
        return jnp.mean(model(x, language, language_mask).structured ** 2)

    _, grads = nnx.value_and_grad(loss_fn)(module, visual)
    assert all(jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree.leaves(grads))
