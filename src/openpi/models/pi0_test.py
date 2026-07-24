import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

import openpi.models.pi0_config as _pi0_config


def _get_frozen_state(config: _pi0_config.Pi0Config) -> nnx.State:
    abstract_model = nnx.eval_shape(config.create, jax.random.key(0))

    freeze_filter = config.get_freeze_filter()
    return nnx.state(abstract_model, nnx.All(nnx.Param, freeze_filter)).flat_state()


def _structural_observation(config: _pi0_config.Pi0Config):
    observation = config.fake_obs(1)
    boxes = jnp.zeros((1, 3, 2, 4, 4), dtype=jnp.float32)
    boxes = boxes.at[..., 0, :].set(jnp.asarray([0.0, 0.0, 0.5, 0.5]))
    boxes = boxes.at[..., 1, :].set(jnp.asarray([0.5, 0.5, 0.5, 0.5]))
    visible = jnp.zeros((1, 3, 2, 4), dtype=jnp.bool_).at[..., :2].set(True)
    object_ids = jnp.zeros((1, 3, 2, 4), dtype=jnp.int32)
    object_ids = object_ids.at[..., 0].set(10).at[..., 1].set(20)
    segmentation = jnp.zeros((1, 3, 2, 32, 32), dtype=jnp.int32)
    segmentation = segmentation.at[..., :16, :16].set(10)
    segmentation = segmentation.at[..., 16:, 16:].set(20)
    return observation.replace(
        object_boxes=boxes,
        object_masks=visible,
        object_ids=object_ids,
        object_relevance=jnp.zeros_like(visible).at[..., 0].set(True),
        object_mask_valid=visible,
        segmentation_history=segmentation,
        structural_domain_valid=jnp.ones((1, 3, 2), dtype=jnp.bool_),
    )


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


def test_por_freezes_everything_except_adapter():
    config = _pi0_config.Pi0Config(
        pi05=True,
        action_horizon=10,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        por=True,
        por_visual_dim=24,
        por_attention_dim=16,
    )
    abstract_model = nnx.eval_shape(config.create, jax.random.key(0))
    frozen = nnx.state(abstract_model, nnx.All(nnx.Param, config.get_freeze_filter())).flat_state()
    trainable = nnx.state(
        abstract_model,
        nnx.All(nnx.Param, nnx.Not(config.get_freeze_filter())),
    ).flat_state()
    assert frozen
    assert trainable
    assert all("por_adapter" not in path for path in frozen)
    assert all("por_adapter" in path for path in trainable)


def test_por_zero_projection_preserves_prefix_loss_and_actions_exactly():
    key = jax.random.key(20)
    baseline_config = _pi0_config.Pi0Config(
        pi05=True,
        action_horizon=10,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
    )
    por_config = _pi0_config.Pi0Config(
        pi05=True,
        action_horizon=10,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        por=True,
        por_visual_dim=24,
        por_attention_dim=16,
    )
    baseline = baseline_config.create(key)
    _, baseline_state = nnx.split(baseline)
    por_model = por_config.load(baseline_state.to_pure_dict(), allow_missing_optional_adapter_params=True)
    observation = por_config.fake_obs(1)
    actions = por_config.fake_act(1)
    noise = jax.random.normal(jax.random.key(21), actions.shape)
    time = jnp.asarray([0.35], dtype=jnp.float32)

    baseline_prefix = baseline.embed_prefix(observation)[0]
    por_prefix = por_model.embed_prefix(observation)[0]
    baseline_loss, _ = baseline.compute_loss_with_diagnostics(
        jax.random.key(22), observation, actions, noise=noise, time=time
    )
    por_loss, _ = por_model.compute_loss_with_diagnostics(
        jax.random.key(23), observation, actions, noise=noise, time=time
    )
    baseline_actions = baseline.sample_actions(key, observation, noise=noise, num_steps=2)
    por_actions = por_model.sample_actions(key, observation, noise=noise, num_steps=2)

    assert jnp.array_equal(baseline_prefix, por_prefix)
    assert jnp.array_equal(baseline_loss, por_loss)
    assert jnp.array_equal(baseline_actions, por_actions)


def test_por_optimizer_step_does_not_update_frozen_parameters():
    config = _pi0_config.Pi0Config(
        pi05=True,
        action_horizon=10,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        por=True,
        por_visual_dim=24,
        por_attention_dim=16,
        train_spatial_augmentation=False,
    )
    model = config.create(jax.random.key(30))
    freeze_filter = config.get_freeze_filter()
    trainable_filter = nnx.All(nnx.Param, nnx.Not(freeze_filter))
    params = nnx.state(model, trainable_filter)
    frozen_before = jax.tree.map(
        lambda value: np.array(jax.device_get(value), copy=True),
        nnx.state(model, nnx.All(nnx.Param, freeze_filter)).to_pure_dict(),
    )
    trainable_before = jax.tree.map(
        lambda value: np.array(jax.device_get(value), copy=True),
        params.to_pure_dict(),
    )
    gradients = jax.tree.map(jnp.ones_like, params)
    optimizer = optax.sgd(1e-3)
    updates, _ = optimizer.update(gradients, optimizer.init(params), params)
    nnx.update(model, optax.apply_updates(params, updates))
    frozen_after = jax.tree.map(
        lambda value: np.asarray(jax.device_get(value)),
        nnx.state(model, nnx.All(nnx.Param, freeze_filter)).to_pure_dict(),
    )
    trainable_after = jax.tree.map(
        lambda value: np.asarray(jax.device_get(value)),
        nnx.state(model, trainable_filter).to_pure_dict(),
    )

    assert all(
        np.array_equal(before, after)
        for before, after in zip(jax.tree.leaves(frozen_before), jax.tree.leaves(frozen_after), strict=True)
    )
    assert any(
        not np.array_equal(before, after)
        for before, after in zip(jax.tree.leaves(trainable_before), jax.tree.leaves(trainable_after), strict=True)
    )


def _object_progress_config(**kwargs):
    return _pi0_config.Pi0Config(
        pi05=True,
        action_horizon=10,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        object_progress_conditioning=True,
        object_progress_phase_dim=4,
        object_progress_num_slots=4,
        object_progress_visual_dim=24,
        object_progress_attention_dim=16,
        object_progress_residual_cap=0.05,
        train_spatial_augmentation=False,
        **kwargs,
    )


def test_object_progress_freezes_everything_except_unified_conditioner():
    config = _object_progress_config()
    abstract_model = nnx.eval_shape(config.create, jax.random.key(0))
    frozen = nnx.state(abstract_model, nnx.All(nnx.Param, config.get_freeze_filter())).flat_state()
    trainable = nnx.state(
        abstract_model,
        nnx.All(nnx.Param, nnx.Not(config.get_freeze_filter())),
    ).flat_state()
    assert frozen
    assert trainable
    assert all("object_progress_conditioner" not in path for path in frozen)
    assert all("object_progress_conditioner" in path for path in trainable)


def test_object_progress_optimizer_step_does_not_update_frozen_parameters():
    config = _object_progress_config()
    model = config.create(jax.random.key(31))
    freeze_filter = config.get_freeze_filter()
    trainable_filter = nnx.All(nnx.Param, nnx.Not(freeze_filter))
    params = nnx.state(model, trainable_filter)
    frozen_before = jax.tree.map(
        lambda value: np.array(jax.device_get(value), copy=True),
        nnx.state(model, nnx.All(nnx.Param, freeze_filter)).to_pure_dict(),
    )
    trainable_before = jax.tree.map(
        lambda value: np.array(jax.device_get(value), copy=True),
        params.to_pure_dict(),
    )
    gradients = jax.tree.map(jnp.ones_like, params)
    optimizer = optax.sgd(1e-3)
    updates, _ = optimizer.update(gradients, optimizer.init(params), params)
    nnx.update(model, optax.apply_updates(params, updates))
    frozen_after = jax.tree.map(
        lambda value: np.asarray(jax.device_get(value)),
        nnx.state(model, nnx.All(nnx.Param, freeze_filter)).to_pure_dict(),
    )
    trainable_after = jax.tree.map(
        lambda value: np.asarray(jax.device_get(value)),
        nnx.state(model, trainable_filter).to_pure_dict(),
    )

    assert all(
        np.array_equal(before, after)
        for before, after in zip(jax.tree.leaves(frozen_before), jax.tree.leaves(frozen_after), strict=True)
    )
    assert any(
        not np.array_equal(before, after)
        for before, after in zip(jax.tree.leaves(trainable_before), jax.tree.leaves(trainable_after), strict=True)
    )


def test_object_progress_zero_init_migrates_checkpoint_and_preserves_baseline_exactly():
    key = jax.random.key(40)
    baseline_config = _pi0_config.Pi0Config(
        pi05=True,
        action_horizon=10,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        train_spatial_augmentation=False,
    )
    config = _object_progress_config()
    baseline = baseline_config.create(key)
    _, baseline_state = nnx.split(baseline)
    model = config.load(baseline_state.to_pure_dict(), allow_missing_optional_adapter_params=True)
    observation = config.fake_obs(1)
    actions = config.fake_act(1)
    noise = jax.random.normal(jax.random.key(41), actions.shape)
    time = jnp.asarray([0.35], dtype=jnp.float32)

    baseline_prefix = baseline.embed_prefix(observation)[0]
    conditioned_prefix = model.embed_prefix(observation)[0]
    baseline_loss, _ = baseline.compute_loss_with_diagnostics(
        jax.random.key(42), observation, actions, noise=noise, time=time
    )
    conditioned_loss, diagnostics = model.compute_loss_with_diagnostics(
        jax.random.key(43), observation, actions, noise=noise, time=time
    )
    baseline_actions = baseline.sample_actions(key, observation, noise=noise, num_steps=2)
    conditioned_actions = model.sample_actions(key, observation, noise=noise, num_steps=2)

    assert jnp.array_equal(baseline_prefix, conditioned_prefix)
    assert jnp.array_equal(baseline_loss, conditioned_loss)
    assert jnp.array_equal(baseline_actions, conditioned_actions)
    assert diagnostics["object_progress_visual_residual_rms"] == 0.0


def test_object_progress_config_rejects_non_pi05_and_competing_runtime_branches():
    with pytest.raises(ValueError, match="requires pi05"):
        _pi0_config.Pi0Config(object_progress_conditioning=True)
    with pytest.raises(ValueError, match="cannot be enabled together"):
        _object_progress_config(por=True)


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
    torfa = torfa_config.load(baseline_state.to_pure_dict(), allow_missing_optional_adapter_params=True)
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


def test_pi0_sif_prefix_is_label_independent_and_has_exact_zero_residual():
    config = _pi0_config.Pi0Config(
        pi05=True,
        action_horizon=10,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        torfa=True,
        torfa_variant="sif_v1",
    )
    model = config.create(jax.random.key(0))
    observation = config.fake_obs(1)
    labeled_observation = observation.replace(
        object_boxes=jnp.full((1, 3, 2, 16, 4), 17.0),
        object_masks=jnp.ones((1, 3, 2, 16), dtype=jnp.bool_),
        object_ids=jnp.full((1, 3, 2, 16), 99, dtype=jnp.int32),
        object_relevance=jnp.ones((1, 3, 2, 16), dtype=jnp.bool_),
        object_mask_valid=jnp.ones((1, 3, 2, 16), dtype=jnp.bool_),
        segmentation_history=jnp.full((1, 3, 2, 8, 8), 99, dtype=jnp.int32),
        structural_domain_valid=jnp.ones((1, 3, 2), dtype=jnp.bool_),
    )
    expected = model._embed_prefix_with_aux(observation)  # noqa: SLF001
    actual = model._embed_prefix_with_aux(labeled_observation)  # noqa: SLF001
    assert expected[3] is not None
    assert jnp.all(expected[3].residual == 0.0)
    for expected_leaf, actual_leaf in zip(jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True):
        np.testing.assert_array_equal(expected_leaf, actual_leaf)


@pytest.mark.parametrize("variant", ["legacy_v1", "sif_v1"])
def test_fresh_stage1_early_return_has_exact_zero_residual_diagnostics(variant):
    config = _pi0_config.Pi0Config(
        pi05=True,
        action_horizon=10,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        torfa=True,
        torfa_variant=variant,
        torfa_flow_weight=0.0,
        torfa_structural_weight=1.0,
    )
    model = config.create(jax.random.key(42))
    loss, diagnostics = model.compute_loss_with_diagnostics(
        jax.random.key(1),
        _structural_observation(config),
        config.fake_act(1),
        train=True,
    )
    assert jnp.all(jnp.isfinite(loss))
    assert diagnostics["torfa_flow_loss"] == 0.0
    assert diagnostics["torfa_residual_rms"] == 0.0
    assert diagnostics["torfa_residual_max_abs"] == 0.0


def test_fixed_noise_and_time_make_flow_evaluation_paired_and_repeatable():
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
        torfa_structural_weight=0.0,
    )
    baseline = baseline_config.create(jax.random.key(0))
    _, baseline_state = nnx.split(baseline)
    torfa = torfa_config.load(baseline_state.to_pure_dict(), allow_missing_optional_adapter_params=True)
    observation = baseline_config.fake_obs(2)
    actions = baseline_config.fake_act(2)
    noise = jax.random.normal(jax.random.key(2), actions.shape)
    time = jnp.asarray([0.2, 0.8], dtype=jnp.float32)

    baseline_loss, _ = baseline.compute_loss_with_diagnostics(
        jax.random.key(3), observation, actions, noise=noise, time=time
    )
    repeated_loss, _ = baseline.compute_loss_with_diagnostics(
        jax.random.key(4), observation, actions, noise=noise, time=time
    )
    torfa_loss, diagnostics = torfa.compute_loss_with_diagnostics(
        jax.random.key(5), observation, actions, noise=noise, time=time
    )

    assert jnp.array_equal(baseline_loss, repeated_loss)
    assert jnp.array_equal(baseline_loss, torfa_loss)
    assert jnp.allclose(diagnostics["torfa_flow_loss_per_window"], jnp.mean(baseline_loss, axis=-1))


def test_spatial_augmentation_default_is_preserved():
    assert _pi0_config.Pi0Config().train_spatial_augmentation


def test_phase_guarded_freezes_everything_except_adapter():
    config = _pi0_config.Pi0Config(
        pi05=True,
        action_horizon=10,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        phase_guarded=True,
    )
    abstract_model = nnx.eval_shape(config.create, jax.random.key(50))
    frozen = nnx.state(abstract_model, nnx.All(nnx.Param, config.get_freeze_filter())).flat_state()
    trainable = nnx.state(
        abstract_model,
        nnx.All(nnx.Param, nnx.Not(config.get_freeze_filter())),
    ).flat_state()
    assert frozen
    assert trainable
    assert all("phase_guarded_adapter" not in path for path in frozen)
    assert all("phase_guarded_adapter" in path for path in trainable)


def test_phase_guarded_zero_init_preserves_baseline_loss_and_actions_exactly():
    key = jax.random.key(51)
    baseline_config = _pi0_config.Pi0Config(
        pi05=True,
        action_horizon=10,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        train_spatial_augmentation=False,
    )
    guarded_config = _pi0_config.Pi0Config(
        pi05=True,
        action_horizon=10,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        phase_guarded=True,
        train_spatial_augmentation=False,
    )
    baseline = baseline_config.create(key)
    _, baseline_state = nnx.split(baseline)
    guarded = guarded_config.create(key)
    nnx.update(guarded, baseline_state)
    observation = guarded_config.fake_obs(1)
    actions = guarded_config.fake_act(1)
    noise = jax.random.normal(jax.random.key(52), actions.shape)
    time = jnp.asarray([0.35], dtype=jnp.float32)

    baseline_loss, _ = baseline.compute_loss_with_diagnostics(
        jax.random.key(53), observation, actions, noise=noise, time=time
    )
    guarded_loss, diagnostics = guarded.compute_loss_with_diagnostics(
        jax.random.key(54), observation, actions, noise=noise, time=time
    )
    baseline_actions = baseline.sample_actions(key, observation, noise=noise, num_steps=2)
    guarded_actions = guarded.sample_actions(key, observation, noise=noise, num_steps=2)

    assert jnp.array_equal(baseline_loss, guarded_loss)
    assert jnp.array_equal(baseline_actions, guarded_actions)
    assert diagnostics["phase_guarded_residual_rms"] == 0.0


def test_phase_guarded_optimizer_step_leaves_baseline_parameters_unchanged():
    config = _pi0_config.Pi0Config(
        pi05=True,
        action_horizon=10,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        phase_guarded=True,
    )
    model = config.create(jax.random.key(55))
    freeze_filter = config.get_freeze_filter()
    trainable_filter = nnx.All(nnx.Param, nnx.Not(freeze_filter))
    params = nnx.state(model, trainable_filter)
    frozen_before = jax.tree.map(
        lambda value: np.array(jax.device_get(value), copy=True),
        nnx.state(model, nnx.All(nnx.Param, freeze_filter)).to_pure_dict(),
    )
    gradients = jax.tree.map(jnp.ones_like, params)
    optimizer = optax.sgd(1e-3)
    updates, _ = optimizer.update(gradients, optimizer.init(params), params)
    nnx.update(model, optax.apply_updates(params, updates))
    frozen_after = jax.tree.map(
        lambda value: np.asarray(jax.device_get(value)),
        nnx.state(model, nnx.All(nnx.Param, freeze_filter)).to_pure_dict(),
    )
    assert all(
        np.array_equal(before, after)
        for before, after in zip(jax.tree.leaves(frozen_before), jax.tree.leaves(frozen_after), strict=True)
    )
