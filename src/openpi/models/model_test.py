from flax import nnx
import jax
import jax.numpy as jnp
import pytest

from openpi.models import model as _model
from openpi.models import pi0_config
from openpi.models import pi0_fast
from openpi.shared import download
from openpi.shared import nnx_utils


def test_merge_missing_torfa_params_only_fills_torfa_leaves():
    reference = {
        "backbone": {"weight": jnp.ones((2,), dtype=jnp.float32)},
        "torfa": {
            "residual_gate": jnp.asarray(0.0, dtype=jnp.float32),
            "kernel": jnp.ones((2, 2), dtype=jnp.float32),
        },
    }
    loaded = {
        "backbone": {"weight": jnp.zeros((2,), dtype=jnp.float32)},
        "torfa": {"kernel": jnp.zeros((2, 2), dtype=jnp.float32)},
    }

    merged = _model._merge_missing_torfa_params(reference, loaded)  # noqa: SLF001

    assert jnp.array_equal(merged["backbone"]["weight"], loaded["backbone"]["weight"])
    assert jnp.array_equal(merged["torfa"]["kernel"], loaded["torfa"]["kernel"])
    assert jnp.array_equal(merged["torfa"]["residual_gate"], reference["torfa"]["residual_gate"])


def test_model_load_accepts_checkpoint_missing_torfa_gate():
    class Toy(nnx.Module):
        def __init__(self):
            self.backbone = nnx.Param(jnp.ones((2,), dtype=jnp.float32))
            self.torfa = nnx.Dict(
                residual_gate=nnx.Param(jnp.asarray(0.0, dtype=jnp.float32)),
                kernel=nnx.Param(jnp.ones((2, 2), dtype=jnp.float32)),
            )

    class Config:
        def create(self, rng):
            del rng
            return Toy()

    _, state = nnx.split(Toy())
    old_params = state.to_pure_dict()
    del old_params["torfa"]["residual_gate"]

    loaded = _model.BaseModelConfig.load(Config(), old_params)
    loaded_state = nnx.state(loaded).to_pure_dict()
    gate = loaded_state["torfa"]["residual_gate"]
    assert gate.shape == ()
    assert gate.dtype == jnp.float32
    assert jnp.array_equal(gate, jnp.asarray(0.0, dtype=jnp.float32))


def test_v2_model_load_rejects_legacy_torfa_checkpoint():
    class Toy(nnx.Module):
        def __init__(self):
            self.backbone = nnx.Param(jnp.ones((2,), dtype=jnp.float32))
            self.torfa = nnx.Dict(
                residual_gate=nnx.Param(jnp.asarray(0.0, dtype=jnp.float32)),
                residual_proj=nnx.Dict(kernel=nnx.Param(jnp.ones((2, 2), dtype=jnp.float32))),
            )

    class Config:
        torfa_residual_mode = "tanh_gate_v2"

        def create(self, rng):
            del rng
            return Toy()

    _, state = nnx.split(Toy())
    old_params = state.to_pure_dict()
    del old_params["torfa"]["residual_gate"]
    old_params["torfa"]["residual_proj"]["kernel"] = jnp.zeros((2, 2), dtype=jnp.float32)

    with pytest.raises(ValueError, match="cannot load a legacy TORFA checkpoint"):
        _model.BaseModelConfig.load(Config(), old_params)


def test_pi0_model():
    key = jax.random.key(0)
    config = pi0_config.Pi0Config()
    model = config.create(key)

    batch_size = 2
    obs, act = config.fake_obs(batch_size), config.fake_act(batch_size)

    loss = nnx_utils.module_jit(model.compute_loss)(key, obs, act)
    assert loss.shape == (batch_size, config.action_horizon)

    actions = nnx_utils.module_jit(model.sample_actions)(key, obs, num_steps=10)
    assert actions.shape == (batch_size, model.action_horizon, model.action_dim)


def test_pi0_lora_model():
    key = jax.random.key(0)
    config = pi0_config.Pi0Config(paligemma_variant="gemma_2b_lora")
    model = config.create(key)

    batch_size = 2
    obs, act = config.fake_obs(batch_size), config.fake_act(batch_size)

    loss = nnx_utils.module_jit(model.compute_loss)(key, obs, act)
    assert loss.shape == (batch_size, config.action_horizon)

    actions = nnx_utils.module_jit(model.sample_actions)(key, obs, num_steps=10)
    assert actions.shape == (batch_size, model.action_horizon, model.action_dim)


def test_pi0_fast_model():
    key = jax.random.key(0)
    config = pi0_fast.Pi0FASTConfig()
    model = config.create(key)

    batch_size = 2
    obs, act = config.fake_obs(batch_size), config.fake_act(batch_size)

    loss = nnx_utils.module_jit(model.compute_loss)(key, obs, act)
    assert loss.shape == (batch_size,)

    actions = nnx_utils.module_jit(model.sample_actions)(key, obs)
    assert actions.shape == (batch_size, 256)


def test_pi0_fast_lora_model():
    key = jax.random.key(0)
    config = pi0_fast.Pi0FASTConfig(paligemma_variant="gemma_2b_lora")
    model = config.create(key)

    batch_size = 2
    obs, act = config.fake_obs(batch_size), config.fake_act(batch_size)

    loss = nnx_utils.module_jit(model.compute_loss)(key, obs, act)
    assert loss.shape == (batch_size,)

    actions = nnx_utils.module_jit(model.sample_actions)(key, obs)
    assert actions.shape == (batch_size, 256)

    lora_filter = nnx_utils.PathRegex(".*lora.*")
    model_state = nnx.state(model)

    lora_state_elems = list(model_state.filter(lora_filter))
    assert len(lora_state_elems) > 0


@pytest.mark.manual
def test_model_restore():
    key = jax.random.key(0)
    config = pi0_config.Pi0Config()

    batch_size = 2
    obs, act = config.fake_obs(batch_size), config.fake_act(batch_size)

    model = config.load(
        _model.restore_params(download.maybe_download("gs://openpi-assets/checkpoints/pi0_base/params"))
    )

    loss = model.compute_loss(key, obs, act)
    assert loss.shape == (batch_size, config.action_horizon)

    actions = model.sample_actions(key, obs, num_steps=10)
    assert actions.shape == (batch_size, model.action_horizon, model.action_dim)
