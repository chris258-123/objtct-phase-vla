import dataclasses

import flax.nnx as nnx
import flax.traverse_util as traverse_util
import jax
import numpy as np
import pytest
import tyro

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


def test_object_phase_matched_flow_preset_is_frozen_and_requires_bound_artifacts(tmp_path):
    train_config = _config.get_config("object_phase_pi05_libero_matched_flow")
    assert train_config.model.pi05
    assert train_config.model.object_progress_conditioning
    assert not train_config.model.train_spatial_augmentation
    assert train_config.data.split is None
    assert train_config.data.object_progress_split is None
    assert train_config.num_train_steps == 35_000
    assert train_config.data.object_progress_inputs_only
    assert train_config.data.object_progress_sidecar_path is tyro.MISSING
    assert train_config.data.object_progress_annotation_approval_report_path is tyro.MISSING
    assert train_config.data.object_progress_query_index_report_path is tyro.MISSING
    assert train_config.weight_loader.params_path == "/root/autodl-tmp/slotvla_project/checkpoints/pi05_libero/params"
    assert train_config.weight_loader.missing_regex == ".*object_progress_conditioner.*"

    model_config = dataclasses.replace(
        train_config.model,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
    )
    trainable = _trainable_paths(model_config, train_config)
    assert trainable
    assert all("object_progress_conditioner" in "/".join(map(str, path)) for path in trainable)

    index_path = tmp_path / "index.json"
    index_path.write_text("{}")
    data_config = dataclasses.replace(train_config.data, index_path=str(index_path))
    with pytest.raises(ValueError, match="requires bound sidecar"):
        data_config.create(tmp_path, train_config.model)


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


def test_object_progress_fields_survive_the_complete_transform_pipeline(tmp_path, monkeypatch):
    index_path = tmp_path / "index.json"
    sidecar_path = tmp_path / "object_progress"
    approval_report_path = tmp_path / "annotation_approval_report.json"
    query_report_path = tmp_path / "progress_query_index_report.json"
    index_path.write_text("{}")
    sidecar_path.mkdir()
    approval_report_path.write_text("{}")
    query_report_path.write_text("{}")
    monkeypatch.setattr(_config.LiberoPlusDataConfig, "_load_norm_stats", lambda *_: None)
    monkeypatch.setattr(_config, "validate_annotation_approval_report", lambda *_: "a" * 64)
    model_config = pi0_config.Pi0Config(
        pi05=True,
        action_horizon=10,
        discrete_state_input=False,
        object_progress_conditioning=True,
    )
    data_config = _config.LiberoPlusDataConfig(
        index_path=str(index_path),
        split_manifest_path=str(tmp_path / "unused.json"),
        split=None,
        object_progress_sidecar_path=str(sidecar_path),
        object_progress_split="train",
        object_progress_inputs_only=True,
        object_progress_annotation_approval_report_path=str(approval_report_path),
        object_progress_query_index_report_path=str(query_report_path),
    ).create(tmp_path, model_config)
    pipeline = transforms.compose(
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            *data_config.model_transforms.inputs,
        ]
    )
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    progress = {
        "progress_phase_probabilities": np.ones((4,), dtype=np.float16) / 4,
        "progress_role_probabilities": np.ones((3, 17), dtype=np.float16) / 17,
        "progress_visual_slots": np.ones((16, 2048), dtype=np.float16),
        "progress_geometry": np.ones((16, 8), dtype=np.float16),
        "progress_slot_mask": np.ones((16,), dtype=np.bool_),
    }
    transformed = pipeline(
        {
            "observation/image": image,
            "observation/wrist_image": image,
            "observation/state": np.zeros((8,), dtype=np.float32),
            "actions": np.zeros((10, 7), dtype=np.float32),
            "prompt": "pick the object",
            "sample_id": "suite/task/demo_0/0",
            **progress,
        }
    )
    for name, value in progress.items():
        np.testing.assert_array_equal(transformed[name], value)


def test_object_progress_config_fails_closed_for_baseline_or_non_inputs_only(tmp_path, monkeypatch):
    index_path = tmp_path / "index.json"
    sidecar_path = tmp_path / "object_progress"
    approval_report_path = tmp_path / "approval.json"
    query_report_path = tmp_path / "query.json"
    index_path.write_text("{}")
    sidecar_path.mkdir()
    approval_report_path.write_text("{}")
    query_report_path.write_text("{}")
    monkeypatch.setattr(_config.LiberoPlusDataConfig, "_load_norm_stats", lambda *_: None)
    monkeypatch.setattr(_config, "validate_annotation_approval_report", lambda *_: "a" * 64)
    kwargs = {
        "index_path": str(index_path),
        "split_manifest_path": str(tmp_path / "unused.json"),
        "split": None,
        "object_progress_sidecar_path": str(sidecar_path),
        "object_progress_split": "train",
        "object_progress_annotation_approval_report_path": str(approval_report_path),
        "object_progress_query_index_report_path": str(query_report_path),
    }
    baseline = pi0_config.Pi0Config(pi05=True, action_horizon=10, discrete_state_input=False)
    with pytest.raises(ValueError, match="object_progress_conditioning"):
        _config.LiberoPlusDataConfig(object_progress_inputs_only=True, **kwargs).create(tmp_path, baseline)
    conditioned = pi0_config.Pi0Config(
        pi05=True,
        action_horizon=10,
        discrete_state_input=False,
        object_progress_conditioning=True,
    )
    with pytest.raises(ValueError, match="inputs-only"):
        _config.LiberoPlusDataConfig(object_progress_inputs_only=False, **kwargs).create(tmp_path, conditioned)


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
