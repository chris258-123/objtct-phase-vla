import json

import h5py
import numpy as np

from openpi.training.libero_plus import LiberoPlusDataset
from openpi.training.libero_plus import build_index


def _write_fixture(root):
    suite = root / "libero_goal_oc"
    suite.mkdir()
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
        segmentation = np.zeros((4, 4, 4), dtype=np.uint8)
        segmentation[:, :2, :2] = 10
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
    assert np.all((sample["object_boxes"] >= 0.0) & (sample["object_boxes"] <= 1.0))
