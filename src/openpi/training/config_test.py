import dataclasses

import flax.nnx as nnx
import flax.traverse_util as traverse_util
import jax
import numpy as np

from openpi.models import sif_manifest
import openpi.models.pi0_config as pi0_config
from openpi.training import config as _config
from openpi.training import train_state
import openpi.transforms as transforms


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


def test_torfa_v2_freezes_residual_path_in_stage1_and_opens_it_in_stage2():
    stage1 = _config.get_config("torfa_v2_pi05_libero_stage1")
    stage2 = _config.get_config("torfa_v2_pi05_libero_stage2")

    assert stage1.model.torfa_residual_mode == stage2.model.torfa_residual_mode == "tanh_gate_v2"
    assert stage1.num_train_steps == stage2.num_train_steps == 30_000

    model_config = dataclasses.replace(
        stage1.model,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
    )
    stage1_paths = {"/".join(map(str, path)) for path in _trainable_paths(model_config, stage1)}
    stage2_paths = {"/".join(map(str, path)) for path in _trainable_paths(model_config, stage2)}

    assert "torfa/residual_gate" not in stage1_paths
    assert not any(path.startswith("torfa/residual_proj/") for path in stage1_paths)
    assert "torfa/residual_gate" in stage2_paths
    assert any(path.startswith("torfa/residual_proj/") for path in stage2_paths)


def test_sif_gated_configs_form_a_complete_two_stage_training_path():
    stage1 = _config.get_config("sif_gated_pi05_libero_stage1")
    stage2 = _config.get_config("sif_gated_pi05_libero_stage2")

    assert stage1.model.torfa_variant == stage2.model.torfa_variant == "sif_v1"
    assert stage1.model.torfa_residual_mode == stage2.model.torfa_residual_mode == "tanh_gate_v2"
    assert stage1.model.torfa_flow_weight == 0.0
    assert stage2.model.torfa_flow_weight == 1.0
    assert stage1.model.torfa_structural_weight == 1.0
    assert stage2.model.torfa_structural_weight == 0.05
    assert stage1.num_train_steps == stage2.num_train_steps == 30_000
    assert stage1.data.split == stage2.data.split == "train"

    model_config = dataclasses.replace(
        stage1.model,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
    )
    stage1_paths = {"/".join(map(str, path)) for path in _trainable_paths(model_config, stage1)}
    stage2_paths = {"/".join(map(str, path)) for path in _trainable_paths(model_config, stage2)}
    assert "torfa/background_query" in stage1_paths
    assert "torfa/background_bias" in stage1_paths
    assert any(path.startswith("torfa/identity_proj/") for path in stage1_paths)
    assert "torfa/residual_gate" not in stage1_paths
    assert not any(path.startswith("torfa/residual_proj/") for path in stage1_paths)
    assert "torfa/residual_gate" in stage2_paths
    assert any(path.startswith("torfa/residual_proj/") for path in stage2_paths)


def test_libero_plus_auxiliary_fields_survive_the_complete_transform_pipeline(tmp_path, monkeypatch):
    index_path = tmp_path / "index.json"
    manifest_path = tmp_path / "split.json"
    index_path.write_text("{}")
    manifest_path.write_text("{}")
    monkeypatch.setattr(_config.LiberoPlusDataConfig, "_load_norm_stats", lambda *_: None)
    model_config = pi0_config.Pi0Config(pi05=True, action_horizon=10, discrete_state_input=False)
    data_config = _config.LiberoPlusDataConfig(
        index_path=str(index_path),
        split_manifest_path=str(manifest_path),
    ).create(tmp_path, model_config)
    pipeline = transforms.compose(
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            *data_config.model_transforms.inputs,
        ]
    )
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    segmentation_history = np.zeros((3, 2, 4, 4), dtype=np.int32)
    structural_domain_valid = np.asarray([[False, False], [True, True], [True, True]])
    transformed = pipeline(
        {
            "observation/image": image,
            "observation/wrist_image": image,
            "observation/state": np.zeros((8,), dtype=np.float32),
            "actions": np.zeros((10, 7), dtype=np.float32),
            "prompt": "pick the object",
            "object_boxes": np.zeros((3, 2, 16, 4), dtype=np.float32),
            "object_masks": np.zeros((3, 2, 16), dtype=np.bool_),
            "object_ids": np.zeros((3, 2, 16), dtype=np.int32),
            "object_relevance": np.zeros((3, 2, 16), dtype=np.bool_),
            "object_mask_valid": np.zeros((3, 2, 16), dtype=np.bool_),
            "segmentations": {
                "base_0_rgb": segmentation_history[-1, 0],
                "left_wrist_0_rgb": segmentation_history[-1, 1],
            },
            "segmentation_history": segmentation_history,
            "structural_domain_valid": structural_domain_valid,
            "image_history": {
                "base_0_rgb": np.zeros((3, 4, 4, 3), dtype=np.uint8),
                "left_wrist_0_rgb": np.zeros((3, 4, 4, 3), dtype=np.uint8),
            },
            "sample_id": "suite/task/demo_0/0",
        }
    )
    assert transformed["sample_id"] == "suite/task/demo_0/0"
    np.testing.assert_array_equal(transformed["structural_domain_valid"], structural_domain_valid)


def test_sif_v1_stage1_configs_select_exact_declared_adapter_leaves():
    for config_name, variant in (
        ("sif_v1_pi05_libero_stage1_legacy", "legacy_v1"),
        ("sif_v1_pi05_libero_stage1_sif", "sif_v1"),
    ):
        train_config = _config.get_config(config_name)
        assert train_config.model.torfa_variant == variant
        assert train_config.weight_loader.variant == variant
        assert train_config.num_train_steps == train_config.save_interval == 100
        assert train_config.log_interval == 1
        assert train_config.batch_size == 8
        assert train_config.num_workers == 2
        assert train_config.ema_decay is None
        assert not train_config.wandb_enabled

        model_config = dataclasses.replace(
            train_config.model,
            paligemma_variant="dummy",
            action_expert_variant="dummy",
        )
        params = nnx.state(model_config.create(jax.random.key(0)), nnx.Param)
        actual_paths = tuple(
            sorted("/".join(map(str, path)) for path in params.filter(train_config.trainable_filter).flat_state())
        )
        expected_paths = tuple(sorted(sif_manifest.trainable_adapter_paths(params.to_pure_dict(), variant)))
        assert actual_paths == expected_paths


def test_train_state_explicitly_merges_canonical_legacy_common_into_sif_target():
    train_config = _config.get_config("sif_v1_pi05_libero_stage1_sif")
    model_config = dataclasses.replace(
        train_config.model,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
    )
    train_config = dataclasses.replace(train_config, model=model_config)
    model_rng = jax.random.key(9)
    canonical_legacy = dataclasses.replace(model_config, torfa_variant="legacy_v1").create(model_rng)
    direct_target = model_config.create(model_rng)
    merged_target = train_state._create_model_with_sif_v1_canonical_common(  # noqa: SLF001
        train_config, model_rng
    )
    canonical_params = nnx.state(canonical_legacy, nnx.Param).to_pure_dict()
    direct_params = nnx.state(direct_target, nnx.Param).to_pure_dict()
    merged_params = nnx.state(merged_target, nnx.Param).to_pure_dict()
    sif_manifest.assert_common_params_identical(canonical_params, merged_params)

    direct_specific = sif_manifest.partition_adapter_params(direct_params, "sif_v1").specific
    merged_specific = sif_manifest.partition_adapter_params(merged_params, "sif_v1").specific
    for path, direct_value in direct_specific.items():
        np.testing.assert_array_equal(direct_value, merged_specific[path])

    flat_canonical = traverse_util.flatten_dict(canonical_params, sep="/")
    flat_merged = traverse_util.flatten_dict(merged_params, sep="/")
    for path, canonical_value in flat_canonical.items():
        if not path.startswith("torfa/"):
            np.testing.assert_array_equal(canonical_value, flat_merged[path])
