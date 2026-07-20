import json

import h5py
import numpy as np

from openpi.training.libero_plus import LiberoPlusDataset
from openpi.training.libero_plus import LiberoPlusIndex
from openpi.training.libero_plus import LiberoPlusIndexEntry
from openpi.training.libero_plus import build_index
from openpi.training.libero_plus import build_split_manifest


def _write_fixture(root, *, segmentation_dtype=np.uint8, fractional=False):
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
                    for _ in range(4)
                ],
                "ego_boxes": [
                    {
                        "blue cube": [5, [0.2, 0.2, 0.2, 0.2]],
                        "red cube": [10, [0.5, 0.5, 0.25, 0.25]],
                    }
                    for _ in range(4)
                ],
            }
        }
    }
    (suite / "metainfo.json").write_text(json.dumps(meta))
    with h5py.File(suite / f"{task}_demo.hdf5", "w") as shard:
        demo = shard.create_group("data/demo_0")
        obs = demo.create_group("obs")
        shape = (4, 4, 4, 3)
        for name in ("agentview_rgb", "eye_in_hand_rgb"):
            obs.create_dataset(name, data=np.arange(np.prod(shape), dtype=np.uint8).reshape(shape))
        segmentation = np.zeros((4, 4, 4), dtype=segmentation_dtype)
        segmentation[:, :2, :2] = 10
        if fractional:
            segmentation[:, 3, 3] = 0.5
        for name in ("agentview_seg", "eye_in_hand_seg"):
            obs.create_dataset(name, data=segmentation)
        obs.create_dataset("ee_states", data=np.ones((4, 6), dtype=np.float64))
        obs.create_dataset("gripper_states", data=np.ones((4, 2), dtype=np.float64))
        demo.create_dataset("actions", data=np.ones((4, 7), dtype=np.float64))
    return root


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
