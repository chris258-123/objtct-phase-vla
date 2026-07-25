import dataclasses
import json

import h5py
import numpy as np
import pytest

from openpi.training.libero_plus import LiberoPlusDataset
from openpi.training.libero_plus import LiberoPlusIndex
from openpi.training.libero_plus import LiberoPlusIndexEntry
from openpi.training.libero_plus import build_index
from openpi.training.libero_plus import build_split_manifest
from openpi.training.object_progress_sidecar import ARRAY_SPECS as OBJECT_PROGRESS_ARRAY_SPECS
from openpi.training.object_progress_sidecar import FLIP_CONTRACT
from openpi.training.object_progress_sidecar import OPENPI_VIEW_NAMES
from openpi.training.object_progress_sidecar import SOURCE_FINGERPRINT_KEYS
from openpi.training.object_progress_sidecar import SOURCE_VIEW_NAMES
from openpi.training.object_progress_sidecar import VIEW_MAPPING
from openpi.training.object_progress_sidecar import file_sha256
from openpi.training.progress_sidecar import validate_annotation_approval_report


def _write_fixture(root, *, segmentation_dtype=np.uint8, fractional=False, num_frames=4):
    suite = root / "libero_goal_oc"
    suite.mkdir(parents=True)
    task = "pick_the_red_cube"
    meta = {
        task: {
            "demo_0": {
                "task_description": "pick the red cube",
                "task_nouns": ["robot", "red cube"],
                "exo_boxes": [
                    {
                        "blue cube": [5, [0.1, 0.1, 0.2, 0.2]],
                        "red cube": [10, [0.25, 0.25, 0.25, 0.25]],
                    }
                    for _ in range(num_frames)
                ],
                "ego_boxes": [
                    {
                        "blue cube": [5, [0.2, 0.2, 0.2, 0.2]],
                        "red cube": [10, [0.5, 0.5, 0.25, 0.25]],
                    }
                    for _ in range(num_frames)
                ],
            }
        }
    }
    (suite / "metainfo.json").write_text(json.dumps(meta))
    with h5py.File(suite / f"{task}_demo.hdf5", "w") as shard:
        demo = shard.create_group("data/demo_0")
        obs = demo.create_group("obs")
        shape = (num_frames, 4, 4, 3)
        for name in ("agentview_rgb", "eye_in_hand_rgb"):
            obs.create_dataset(name, data=np.arange(np.prod(shape), dtype=np.uint8).reshape(shape))
        segmentation = np.zeros((num_frames, 4, 4), dtype=segmentation_dtype)
        segmentation[:, :2, :2] = 10
        if fractional:
            segmentation[:, 3, 3] = 0.5
        for name in ("agentview_seg", "eye_in_hand_seg"):
            obs.create_dataset(name, data=segmentation)
        obs.create_dataset("ee_states", data=np.ones((num_frames, 6), dtype=np.float64))
        obs.create_dataset("gripper_states", data=np.ones((num_frames, 2), dtype=np.float64))
        demo.create_dataset("actions", data=np.ones((num_frames, 7), dtype=np.float64))
    return root


def _write_approval_report(path):
    source_root = path.parent / "source_annotations"
    source_report_path = source_root / "finalization_report.json"
    provenance = {
        "pipeline_version": "phase_annotation_v2.8_strict_retry_reannotation_v1",
        "prompt_version": "provla_coarse_alignment_v1",
        "vlm_model": "doubao-seed-2-0-pro-260215",
    }
    source_items = []
    approval_items = []
    for row in range(113):
        episode = f"libero_goal_oc/{row:04d}"
        source_output = source_root / "annotations" / "libero_goal_oc" / f"episode_{row:04d}.json"
        output = path.parent / "approved_annotations" / "libero_goal_oc" / f"episode_{row:04d}.json"
        source_output.parent.mkdir(parents=True, exist_ok=True)
        output.parent.mkdir(parents=True, exist_ok=True)
        source_output.write_text(
            json.dumps({"frame_labels": {"uncertainty_mask": [False]}, "provenance": provenance})
        )
        output.write_text(json.dumps({"frame_labels": {"uncertainty_mask": [True]}, "provenance": provenance}))
        source_items.append(
            {
                "episode": episode,
                "status": "completed",
                "output": str(source_output),
                "sha256": file_sha256(source_output),
            }
        )
        approval_items.append(
            {
                "episode": episode,
                "decision": "approved",
                "output": str(output),
                "sha256": file_sha256(output),
                "source_output": str(source_output),
                "source_sha256": file_sha256(source_output),
                "transformation": "segment_start_boundary_radius_v1",
            }
        )
    source_report_path.parent.mkdir(parents=True, exist_ok=True)
    source_report_path.write_text(
        json.dumps(
            {
                "format": "phase_manual_annotation_finalization_report_v1",
                "total": 113,
                "complete": True,
                "items": source_items,
            }
        )
    )
    path.write_text(
        json.dumps(
            {
                "format": "phase_agent_assisted_annotation_approval_v1",
                "release_id": "full_remaining_113_agent_assisted_v1",
                "annotation_class": "vlm_agent_assisted",
                "total": 113,
                "complete": True,
                "human_review_claimed": False,
                "approval": {
                    "status": "approved",
                    "authority": "research_owner",
                    "approved_by": "research_owner",
                    "approved_at": "2026-07-25T00:00:00Z",
                    "purpose": "object_progress_training",
                },
                "source_finalization_report": str(source_report_path),
                "source_finalization_report_sha256": file_sha256(source_report_path),
                "normalization": {
                    "method": "segment_start_boundary_radius_v1",
                    "field": "frame_labels.uncertainty_mask",
                    "source_provenance_preserved": True,
                },
                "items": approval_items,
            }
        )
    )
    assert validate_annotation_approval_report(path) == file_sha256(path)
    return path


def _write_object_progress_sidecar(path, *, index_path, index):
    path.mkdir()
    rows = 3
    arrays = {
        "progress_phase_probabilities": np.full((rows, 4), 0.25, dtype=np.float16),
        "progress_role_probabilities": np.zeros((rows, 3, 17), dtype=np.float16),
        "progress_visual_slots": np.ones((rows, 16, 2048), dtype=np.float16),
        "progress_geometry": np.ones((rows, 16, 8), dtype=np.float16),
        "progress_slot_mask": np.ones((rows, 16), dtype=np.bool_),
        "split_ids": np.asarray([0, 0, 0], dtype=np.uint8),
    }
    arrays["progress_role_probabilities"][..., 0] = 1
    records = {}
    for name, (filename, _, _) in OBJECT_PROGRESS_ARRAY_SPECS.items():
        np.save(path / filename, arrays[name], allow_pickle=False)
        records[name] = {
            "filename": filename,
            "sha256": file_sha256(path / filename),
            "shape": list(arrays[name].shape),
            "dtype": arrays[name].dtype.name,
        }
    sample_ids = [f"libero_goal_oc/pick_the_red_cube/demo_0/{row}" for row in range(rows)]
    sample_path = path / "sample_ids.json"
    sample_path.write_text(json.dumps(sample_ids))
    approval_report_path = path / "annotation_approval_report.json"
    _write_approval_report(approval_report_path)
    approval_sha256 = file_sha256(approval_report_path)
    query_report_path = path / "progress_query_index_report.json"
    query_report_path.write_text(
        json.dumps(
            {
                "status": "PASS",
                "format_version": "progress_query_index_v2",
                "manifest_sha256": "a" * 64,
                "annotation_approval_report_sha256": approval_sha256,
                "future_frame_inputs": False,
            }
        )
    )
    query_report_sha256 = file_sha256(query_report_path)
    progress_config = {
        "model": {
            "feature_dim": 2048,
            "belief_dim": 256,
            "geometry_dim": 8,
            "history": 8,
            "max_slots": 16,
            "dropout": 0.1,
        },
        "epochs": 1,
        "query_stride": 1,
        "episodes_per_step": 1,
        "learning_rate": 0.001,
        "weight_decay": 0.0,
        "seed": 1,
        "train_episodes": 1,
        "val_episodes": 1,
    }
    normalization = {
        "proprio_mean": [0.0] * 8,
        "proprio_std": [1.0] * 8,
        "action_mean": [0.0] * 7,
        "action_std": [1.0] * 7,
        "geometry_mean": [0.0] * 8,
        "geometry_std": [1.0] * 8,
    }
    (path / "progress_config.json").write_text(json.dumps(progress_config))
    (path / "normalization.json").write_text(json.dumps(normalization))
    fingerprints = dict.fromkeys(SOURCE_FINGERPRINT_KEYS, "1" * 64)
    fingerprints["index_report"] = query_report_sha256
    report = {
        "status": "PASS",
        "schema": "object_progress_action_v3",
        "rows": rows,
        "manifest_sha256": "a" * 64,
        "progress_checkpoint_sha256": "b" * 64,
        "progress_config_sha256": file_sha256(path / "progress_config.json"),
        "normalization_sha256": file_sha256(path / "normalization.json"),
        "annotation_approval_report_sha256": approval_sha256,
        "progress_query_index_report_sha256": query_report_sha256,
        "libero_plus_index_sha256": file_sha256(index_path),
        "libero_plus_index_source_fingerprint": index.source_fingerprint,
        "orientation": "training_horizontal_flip",
        "flip_contract": FLIP_CONTRACT,
        "source_views": list(SOURCE_VIEW_NAMES),
        "openpi_views": list(OPENPI_VIEW_NAMES),
        "view_mapping": VIEW_MAPPING,
        "query_stride": 1,
        "action_horizon": 10,
        "causal_episode_traversal": True,
        "future_frame_inputs": False,
        "source_fingerprints": fingerprints,
        "checkpoint_source_fingerprints": fingerprints,
        "sample_ids": {"filename": sample_path.name, "rows": rows, "sha256": file_sha256(sample_path)},
        "arrays": records,
    }
    (path / "report.json").write_text(json.dumps(report))
    return path, approval_report_path, query_report_path


def test_index_join_and_early_history(tmp_path):
    root = _write_fixture(tmp_path)
    index = build_index(root, tmp_path / "index.json", action_horizon=2, history_frames=3, max_objects=2)
    assert len(index) == 3
    assert index[0].task == "pick_the_red_cube"
    assert index[0].demo == "demo_0"
    dataset = LiberoPlusDataset(index)
    sample = dataset[0]
    assert sample["observation/state"].shape == (8,)
    assert sample["actions"].shape == (2, 7)
    assert sample["object_boxes"].shape == (3, 2, 2, 4)
    assert sample["object_masks"].shape == (3, 2, 2)
    assert sample["object_ids"].dtype == np.int32
    assert np.all(sample["object_ids"][:, :, 0] == 10)
    assert np.all(sample["object_relevance"][:, :, 0])
    assert not np.any(sample["object_relevance"][:, :, 1])
    assert np.all(sample["object_mask_valid"][:, :, 0])
    assert not np.any(sample["object_mask_valid"][:, :, 1])
    assert sample["segmentation_history"].shape == (3, 2, 4, 4)
    assert sample["image_history"]["base_0_rgb"].shape == (3, 4, 4, 3)
    np.testing.assert_array_equal(sample["structural_domain_valid"], [[False, False], [False, False], [True, True]])
    assert np.all((sample["object_boxes"] >= 0.0) & (sample["object_boxes"] <= 1.0))


def test_object_progress_sidecar_uses_all_sidecar_rows_flips_images_and_returns_inputs_only(tmp_path):
    root = _write_fixture(tmp_path / "data", num_frames=12)
    index_path = tmp_path / "index.json"
    index = build_index(root, index_path, action_horizon=10, history_frames=3, max_objects=2)
    raw = LiberoPlusDataset(index)[0]
    sidecar, approval_report, query_report = _write_object_progress_sidecar(
        tmp_path / "object_progress", index_path=index_path, index=index
    )
    dataset = LiberoPlusDataset(
        index_path,
        object_progress_sidecar=sidecar,
        object_progress_split=None,
        object_progress_inputs_only=True,
        object_progress_annotation_approval_report=approval_report,
        object_progress_query_index_report=query_report,
    )
    assert len(dataset) == 3
    sample = dataset[0]
    np.testing.assert_array_equal(sample["observation/image"], np.flip(raw["observation/image"], axis=1))
    assert sample["progress_phase_probabilities"].shape == (4,)
    assert sample["progress_role_probabilities"].shape == (3, 17)
    assert sample["progress_visual_slots"].shape == (16, 2048)
    assert sample["progress_geometry"].shape == (16, 8)
    assert sample["progress_slot_mask"].shape == (16,)
    assert "object_boxes" not in sample


def test_object_progress_full_data_uses_sidecar_episode_allowlist(tmp_path):
    root = _write_fixture(tmp_path / "data", num_frames=12)
    index_path = tmp_path / "index.json"
    index = build_index(root, index_path, action_horizon=10, history_frames=3, max_objects=2)
    incomplete_index = dataclasses.replace(
        index,
        entries=(*index.entries, dataclasses.replace(index.entries[0], demo="demo_1")),
    )
    incomplete_index.save(index_path)
    sidecar, approval_report, query_report = _write_object_progress_sidecar(
        tmp_path / "object_progress", index_path=index_path, index=incomplete_index
    )

    dataset = LiberoPlusDataset(
        index_path,
        object_progress_sidecar=sidecar,
        object_progress_split=None,
        object_progress_inputs_only=True,
        object_progress_annotation_approval_report=approval_report,
        object_progress_query_index_report=query_report,
    )
    assert len(dataset) == 3
    assert {f"{entry.suite}/{entry.task}/{entry.demo}" for entry in dataset.entries} == {
        "libero_goal_oc/pick_the_red_cube/demo_0"
    }


def test_object_progress_sidecar_cannot_mix_with_legacy_sidecar(tmp_path):
    root = _write_fixture(tmp_path / "data", num_frames=12)
    index_path = tmp_path / "index.json"
    index = build_index(root, index_path, action_horizon=10, history_frames=3, max_objects=2)
    sidecar, approval_report, query_report = _write_object_progress_sidecar(
        tmp_path / "object_progress", index_path=index_path, index=index
    )
    phase_sidecar = tmp_path / "phase_only"
    phase_sidecar.mkdir()
    np.save(phase_sidecar / "phase_probabilities.float16.npy", np.full((3, 4), 0.25, dtype=np.float16))
    np.save(phase_sidecar / "split_ids.uint8.npy", np.asarray([0, 0, 1], dtype=np.uint8))
    (phase_sidecar / "sample_ids.txt").write_text(
        "libero_goal_oc/pick_the_red_cube/demo_0/0\n"
        "libero_goal_oc/pick_the_red_cube/demo_0/1\n"
        "libero_goal_oc/pick_the_red_cube/demo_0/2\n"
    )
    (phase_sidecar / "report.json").write_text(json.dumps({"status": "PASS", "rows": 3}))
    with pytest.raises(ValueError, match="mutually exclusive"):
        LiberoPlusDataset(
            index,
            phase_only_sidecar=phase_sidecar,
            phase_only_split="train",
            object_progress_sidecar=sidecar,
            object_progress_split="train",
            object_progress_inputs_only=True,
            object_progress_annotation_approval_report=approval_report,
            object_progress_query_index_report=query_report,
        )


def test_structural_domain_accepts_integral_float_values_and_rejects_fractional_values(tmp_path):
    integral_root = _write_fixture(tmp_path / "integral", segmentation_dtype=np.float32)
    integral_index = build_index(integral_root, tmp_path / "integral_index.json", action_horizon=2, history_frames=3)
    assert np.all(LiberoPlusDataset(integral_index)[0]["structural_domain_valid"][-1])

    fractional_root = _write_fixture(tmp_path / "fractional", segmentation_dtype=np.float32, fractional=True)
    fractional_index = build_index(
        fractional_root, tmp_path / "fractional_index.json", action_horizon=2, history_frames=3
    )
    assert not np.any(LiberoPlusDataset(fractional_index)[0]["structural_domain_valid"][-1])


def _write_split_fixture(tmp_path):
    shard_path = tmp_path / "shared.hdf5"
    with h5py.File(shard_path, "w") as shard:
        data = shard.create_group("data")
        for demo, num_frames in [(f"demo_{index}", 30) for index in range(11)] + [("demo_11", 5)]:
            data.create_group(demo).create_dataset("actions", data=np.zeros((num_frames, 7), dtype=np.float32))

    entries = []
    metainfo_path = tmp_path / "metainfo.json"
    metainfo_path.write_text("{}")
    for task_index in range(40):
        suite = f"suite_{task_index // 10}"
        task = f"task_{task_index:02d}"
        for demo in (f"demo_{index}" for index in range(11)):
            entries.extend(
                LiberoPlusIndexEntry(
                    suite=suite,
                    task=task,
                    demo=demo,
                    frame=frame,
                    hdf5_path=str(shard_path),
                    metainfo_path=str(metainfo_path),
                    num_frames=30,
                )
                for frame in range(21)
            )
    index = LiberoPlusIndex(
        entries=tuple(entries),
        root=str(tmp_path),
        action_horizon=10,
        history_frames=3,
        max_objects=32,
        stride=1,
        source_fingerprint="fixture-source",
    )
    index_path = tmp_path / "index.json"
    index.save(index_path)
    return index_path


def test_demo_split_is_deterministic_disjoint_and_stratified_to_512(tmp_path):
    index_path = _write_split_fixture(tmp_path)
    first_path = tmp_path / "split_first.json"
    second_path = tmp_path / "split_second.json"
    first = build_split_manifest(index_path, first_path)
    second = build_split_manifest(index_path, second_path)

    assert first_path.read_bytes() == second_path.read_bytes()
    assert first.manifest_fingerprint == second.manifest_fingerprint
    assert len(first.strata) == 40
    assert first.evaluation_window_count == 512
    assert sorted(stratum.evaluation_window_count for stratum in first.strata) == [12] * 8 + [13] * 32
    assert all(set(stratum.train_demos).isdisjoint(stratum.validation_demos) for stratum in first.strata)
    assert all(stratum.raw_demo_count == 12 for stratum in first.strata)
    assert all(stratum.eligible_demo_count == 11 for stratum in first.strata)
    assert all(stratum.short_demo_count == 1 for stratum in first.strata)

    train = LiberoPlusDataset(index_path, max_objects=32, split_manifest=first, split="train")
    validation = LiberoPlusDataset(index_path, max_objects=32, split_manifest=first, split="validation")
    evaluation = LiberoPlusDataset(index_path, max_objects=32, split_manifest=first, split="evaluation")
    assert len(train) == 40 * 9 * 21
    assert len(validation) == 40 * 2 * 21
    assert len(evaluation) == 512
    assert (
        tuple(f"{entry.suite}/{entry.task}/{entry.demo}/{entry.frame}" for entry in evaluation.entries)
        == first.evaluation_sample_ids
    )

    selected_per_demo = {}
    for sample_id in first.evaluation_sample_ids:
        suite, task, demo, _ = sample_id.rsplit("/", 3)
        selected_per_demo[suite, task, demo] = selected_per_demo.get((suite, task, demo), 0) + 1
    for stratum in first.strata:
        counts = [selected_per_demo.get((stratum.suite, stratum.task, demo), 0) for demo in stratum.validation_demos]
        assert max(counts) - min(counts) <= 1
