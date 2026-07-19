import flax.nnx as nnx
import flax.traverse_util
import jax
import jax.numpy as jnp

import openpi.models.pi0_config as pi0_config
import openpi.shared.nnx_utils as nnx_utils
from openpi.training import config as _config
from openpi.training import sharding
from openpi.training import weight_loaders
from scripts import eval_torfa
from scripts import train


def _stage1_dummy_config():
    return _config.TrainConfig(
        name="stage1_init_test",
        exp_name="stage1_init_test",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_horizon=10,
            discrete_state_input=False,
            paligemma_variant="dummy",
            action_expert_variant="dummy",
            torfa=True,
            train_spatial_augmentation=False,
            torfa_flow_weight=0.0,
            torfa_structural_weight=1.0,
        ),
        data=_config.FakeDataConfig(),
        freeze_filter=nnx.Not(
            nnx_utils.PathRegex(
                ".*torfa/(slot_queries|task_query|key_proj|value_proj|slot_query_proj|slot_update_proj|carry_proj|box_head|objectness_head|relevance_head).*"
            )
        ),
        weight_loader=weight_loaders.NoOpWeightLoader(),
        ema_decay=None,
        seed=42,
    )


def test_init_anchor_matches_train_initialization_exactly():
    config = _stage1_dummy_config()
    eval_model = eval_torfa.load_model(config, "init")
    train_state, _ = train.init_train_state(
        config, jax.random.split(jax.random.key(42))[1], sharding.make_mesh(1), resume=False
    )
    eval_params = flax.traverse_util.flatten_dict(nnx.state(eval_model).to_pure_dict(), sep="/")
    train_params = flax.traverse_util.flatten_dict(train_state.params.to_pure_dict(), sep="/")

    assert eval_params.keys() == train_params.keys()
    for path in eval_params:
        if not jnp.array_equal(eval_params[path], train_params[path]):
            maximum_difference = jnp.max(
                jnp.abs(eval_params[path].astype(jnp.float32) - train_params[path].astype(jnp.float32))
            )
            raise AssertionError(f"{path}: max_diff={maximum_difference}")


def test_ordinal_noise_and_time_are_repeatable():
    ordinals = jnp.arange(8, dtype=jnp.uint32)
    first_noise, first_time = eval_torfa.paired_noise_and_time(42, ordinals, (10, 32))
    second_noise, second_time = eval_torfa.paired_noise_and_time(42, ordinals, (10, 32))

    assert jnp.array_equal(first_noise, second_noise)
    assert jnp.array_equal(first_time, second_time)
    assert not jnp.array_equal(first_noise[0], first_noise[1])


def test_rms_summary_retains_batches_mean_and_max():
    summary = eval_torfa.summarize_rms(
        {
            "residual_rms": [0.0, 0.0],
            "structured_rms": [0.98, 1.02],
        }
    )

    assert summary["residual_rms"] == {"batches": [0.0, 0.0], "mean": 0.0, "max": 0.0}
    assert summary["structured_rms"]["batches"] == [0.98, 1.02]
    assert summary["structured_rms"]["mean"] == 1.0
    assert summary["structured_rms"]["max"] == 1.02
