import flax.nnx as nnx
import jax
import jax.numpy as jnp
import pytest

import openpi.models.pi0_config as _pi0_config


def _get_frozen_state(config: _pi0_config.Pi0Config) -> nnx.State:
    abstract_model = nnx.eval_shape(config.create, jax.random.key(0))

    freeze_filter = config.get_freeze_filter()
    return nnx.state(abstract_model, nnx.All(nnx.Param, freeze_filter)).flat_state()


def test_pi0_full_finetune():
    config = _pi0_config.Pi0Config()
    state = _get_frozen_state(config)
    assert len(state) == 0


def test_pi0_gemma_lora():
    config = _pi0_config.Pi0Config(paligemma_variant="gemma_2b_lora")
    state = _get_frozen_state(config)
    assert len(state) == 9
    assert all("lora" not in p for p in state)
    assert all("llm" in p for p in state)
    assert all("_1" not in p for p in state)


def test_pi0_action_expert_lora():
    config = _pi0_config.Pi0Config(action_expert_variant="gemma_300m_lora")
    state = _get_frozen_state(config)
    # excluding embedder, rest of the params should be same as gemma_lora.
    assert len(state) == 8
    assert all("lora" not in p for p in state)
    assert all("llm" in p for p in state)
    # all frozen params should have _1 in their path since it's the action expert.
    assert all(any("_1" in p for p in path) for path in state)


def test_pi0_all_lora():
    config = _pi0_config.Pi0Config(paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora")
    state = _get_frozen_state(config)
    # sum of gemma_lora and action_expert_lora's frozen params.
    assert len(state) == 17
    assert all("lora" not in p for p in state)
    assert all("llm" in p for p in state)


def test_torfa_zero_projection_preserves_dummy_pi05_actions():
    key = jax.random.key(0)
    baseline_config = _pi0_config.Pi0Config(
        pi05=True,
        action_horizon=10,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
    )
    torfa_config = _pi0_config.Pi0Config(
        pi05=True,
        action_horizon=10,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        torfa=True,
    )
    baseline = baseline_config.create(key)
    _, baseline_state = nnx.split(baseline)
    torfa = torfa_config.load(baseline_state.to_pure_dict())
    observation = baseline_config.fake_obs(1)
    noise = jax.random.normal(jax.random.key(1), (1, 10, baseline_config.action_dim))

    baseline_actions = baseline.sample_actions(key, observation, noise=noise, num_steps=2)
    torfa_actions = torfa.sample_actions(key, observation, noise=noise, num_steps=2)
    assert jnp.array_equal(baseline_actions, torfa_actions)


def test_torfa_structural_training_requires_labels():
    config = _pi0_config.Pi0Config(
        pi05=True,
        action_horizon=10,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        torfa=True,
        torfa_flow_weight=0.0,
        torfa_structural_weight=1.0,
    )
    model = config.create(jax.random.key(0))
    with pytest.raises(ValueError, match="requires structural labels"):
        model.compute_loss_with_diagnostics(jax.random.key(1), config.fake_obs(1), config.fake_act(1))
