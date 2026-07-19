import flax.nnx as nnx
import jax

import openpi.models.pi0_config as pi0_config
from openpi.training import config as _config


def _trainable_paths(model_config, train_config):
    model = model_config.create(jax.random.key(0))
    return set(nnx.state(model).filter(train_config.trainable_filter).flat_state())


def test_matched_flow_config_has_native_tree_and_stage2_shared_leaves():
    stage2 = _config.get_config("torfa_pi05_libero_stage2")
    matched = _config.get_config("pi05_libero_matched_flow")
    official = _config.get_config("pi05_libero")

    assert stage2.model.torfa
    assert not matched.model.torfa
    assert official.model.train_spatial_augmentation
    assert not stage2.model.train_spatial_augmentation
    assert not matched.model.train_spatial_augmentation
    assert stage2.data.split == matched.data.split == "train"
    assert stage2.seed == matched.seed == 42
    assert stage2.batch_size == matched.batch_size == 8
    assert stage2.num_train_steps == matched.num_train_steps == 30_000
    assert stage2.lr_schedule == matched.lr_schedule
    assert stage2.optimizer == matched.optimizer

    baseline_dummy = pi0_config.Pi0Config(
        pi05=True,
        action_horizon=10,
        discrete_state_input=False,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        torfa=False,
        train_spatial_augmentation=False,
    )
    torfa_dummy = pi0_config.Pi0Config(
        pi05=True,
        action_horizon=10,
        discrete_state_input=False,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        torfa=True,
        train_spatial_augmentation=False,
    )
    baseline_paths = _trainable_paths(baseline_dummy, matched)
    torfa_paths = _trainable_paths(torfa_dummy, stage2)
    torfa_shared_paths = {path for path in torfa_paths if "torfa" not in "/".join(map(str, path))}
    assert baseline_paths == torfa_shared_paths
    assert any("torfa" in "/".join(map(str, path)) for path in torfa_paths)
