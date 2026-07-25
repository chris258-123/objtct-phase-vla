from pathlib import Path

import numpy as np
import pytest

from openpi.training import progress_query_index as query_index
from openpi.training.progress_query import NULL_SLOT
from openpi.training.progress_query_index import FORMAT_VERSION
from openpi.training.progress_query_index import require_exact_episode_coverage
from openpi.training.progress_query_index import select_role_slot_targets


def test_query_index_uses_explicit_owner_approved_release_schema():
    assert FORMAT_VERSION == "progress_query_index_v2"


def test_role_slot_targets_use_persistent_object_ids():
    targets = select_role_slot_targets(
        role_object_ids=np.asarray([70, 40, -1], dtype=np.int32),
        role_valid=np.asarray([True, True, False]),
        active_object_ids=np.asarray([40, 70, -1, 70], dtype=np.int32),
        current_visible=np.asarray([True, False, False, True]),
        geometry=np.asarray(
            [
                [0, 0, 0, 0, 0, 1, 1, 0],
                [0, 0, 0, 0, 0, 1, 0, 0.25],
                [0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 1, 1, 0],
            ],
            dtype=np.float32,
        ),
        track_ids=np.asarray([4, 8, -1, 9], dtype=np.int32),
    )
    assert targets.tolist() == [3, 0, NULL_SLOT]


def test_role_slot_targets_emit_null_when_tracker_has_no_identity():
    targets = select_role_slot_targets(
        role_object_ids=np.asarray([70, 40, -1], dtype=np.int32),
        role_valid=np.asarray([True, True, False]),
        active_object_ids=np.asarray([40, -1, -1, -1], dtype=np.int32),
        current_visible=np.asarray([True, False, False, False]),
        geometry=np.zeros((4, 8), dtype=np.float32),
        track_ids=np.asarray([4, -1, -1, -1], dtype=np.int32),
    )
    assert targets.tolist() == [NULL_SLOT, 0, NULL_SLOT]


def test_episode_coverage_requires_exact_identity_and_order():
    episodes = [
        {"suite": "libero_goal_oc", "episode_id": 30},
        {"suite": "libero_goal_oc", "episode_id": 39},
        {"suite": "libero_object_oc", "episode_id": 361},
    ]
    expected = ["libero_goal_oc/0030", "libero_goal_oc/0039", "libero_object_oc/0361"]
    assert require_exact_episode_coverage(episodes, expected) == expected


@pytest.mark.parametrize(
    "asset_names",
    [
        ["libero_goal_oc/0030"],
        ["libero_goal_oc/0039", "libero_goal_oc/0030"],
        ["libero_goal_oc/0030", "libero_goal_oc/0030"],
        ["libero_goal_oc/0030", "libero_goal_oc/0039", "libero_goal_oc/0040"],
    ],
)
def test_episode_coverage_rejects_gap_reorder_duplicate_or_extra(asset_names):
    episodes = [
        {"suite": "libero_goal_oc", "episode_id": 30},
        {"suite": "libero_goal_oc", "episode_id": 39},
    ]
    with pytest.raises(ValueError, match="exactly cover|duplicate"):
        require_exact_episode_coverage(episodes, asset_names)


class _ReachedAfterAssetBindingError(Exception):
    pass


def test_query_index_uses_semantic_asset_fingerprint_not_manifest_file_hash(tmp_path, monkeypatch):
    manifest_file_hash = "a" * 64
    asset_fingerprint = "b" * 64
    approval_report_hash = "c" * 64
    manifest_path = (tmp_path / "manifest.json").resolve()
    proprio_path = (tmp_path / "proprio.npz").resolve()
    tracked_slots_path = (tmp_path / "tracked_slots.npz").resolve()
    proposal_track_ids_path = (tmp_path / "proposal_track_ids.npy").resolve()

    class Archive(dict):
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

    class FakeSidecar:
        def __init__(self, _directory):
            self.report = {
                "manifest_sha256": manifest_file_hash,
                "annotation_approval_report_sha256": approval_report_hash,
                "eligible_episodes": 1,
            }

    proprio_archive = Archive(
        manifest_sha256=asset_fingerprint,
        episode_names=np.asarray(["suite/0000"]),
        episode_indices=np.asarray([0], dtype=np.int32),
        frame_indices=np.asarray([0], dtype=np.int32),
        split_ids=np.asarray([0], dtype=np.uint8),
        task_indices=np.asarray([0], dtype=np.int16),
    )
    tracked_archive = Archive(
        manifest_sha256=asset_fingerprint,
        track_ids=np.empty((1, 16), dtype=np.int32),
        current_visible=np.empty((1, 16), dtype=np.bool_),
        geometry=np.empty((1, 16, 8), dtype=np.float32),
    )

    def fake_load(path, *args, **kwargs):
        resolved = Path(path).resolve()
        if resolved == proprio_path:
            return proprio_archive
        if resolved == tracked_slots_path:
            return tracked_archive
        if resolved == proposal_track_ids_path:
            raise _ReachedAfterAssetBindingError
        raise AssertionError(f"Unexpected np.load path: {resolved}")

    monkeypatch.setattr(query_index, "ProgressSidecar", FakeSidecar)
    monkeypatch.setattr(query_index, "file_sha256", lambda _path: manifest_file_hash)
    monkeypatch.setattr(
        query_index,
        "load_owner_approved_training_manifest",
        lambda _path: (
            {
                "manifest_sha256": asset_fingerprint,
                "annotation_approval_report_sha256": approval_report_hash,
            },
            [{"suite": "suite", "episode_id": 0}],
        ),
    )
    monkeypatch.setattr(query_index.np, "load", fake_load)

    with pytest.raises(_ReachedAfterAssetBindingError):
        query_index.build_progress_query_index(
            sidecar_dir=tmp_path / "sidecar",
            manifest_path=manifest_path,
            libero_root=tmp_path / "libero",
            proprio_path=proprio_path,
            tracked_slots_path=tracked_slots_path,
            proposal_track_ids_path=proposal_track_ids_path,
            gt_assignments_path=tmp_path / "gt_assignments.npy",
            output_dir=tmp_path / "query_index",
        )
