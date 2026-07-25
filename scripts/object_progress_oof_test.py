from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from object_progress_oof import build_plan
from object_progress_oof import episode_sha256
from object_progress_oof import merge_proposals
from object_progress_oof import merge_sidecars
from object_progress_oof import sha256_file


def _fixtures(tmp_path: Path):
    episodes = [f"suite/{index:04d}" for index in range(10)]
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "manifest_sha256": "a" * 64,
                "items": [{"episode": episode, "training_eligible": True} for episode in episodes],
            }
        ),
        encoding="utf-8",
    )
    episode_indices = np.repeat(np.arange(len(episodes), dtype=np.int16), 2)
    frame_indices = np.tile(np.arange(2, dtype=np.int16), len(episodes))
    proprio_path = tmp_path / "proprio.npz"
    np.savez(
        proprio_path,
        manifest_sha256=np.asarray("a" * 64),
        labels=np.zeros(len(episode_indices), dtype=np.int8),
        episode_names=np.asarray(episodes),
        episode_indices=episode_indices,
        frame_indices=frame_indices,
    )
    index_path = tmp_path / "index.json"
    index_path.write_text("authenticated-index", encoding="utf-8")
    plan_path = tmp_path / "plan.json"
    plan = build_plan(
        manifest_path,
        plan_path,
        index_artifact=index_path,
        proprio_path=proprio_path,
        expected_episode_count=None,
    )
    return episodes, proprio_path, plan_path, plan


def _shard_manifest(tmp_path: Path, paths: dict[int, Path]) -> Path:
    path = tmp_path / "shards.json"
    path.write_text(json.dumps({str(fold): str(value) for fold, value in paths.items()}), encoding="utf-8")
    return path


def test_plan_is_deterministic_and_episode_grouped(tmp_path: Path) -> None:
    episodes, proprio, plan_path, plan = _fixtures(tmp_path)
    second = build_plan(
        tmp_path / "manifest.json",
        tmp_path / "plan_second.json",
        index_artifact=tmp_path / "index.json",
        proprio_path=proprio,
        expected_episode_count=None,
    )
    assert plan["fold_assignment_sha256"] == second["fold_assignment_sha256"]
    assert plan["episode_count"] == len(episodes)
    assert plan["folds"] == 5
    assert all(record["heldout_rows"] == 4 for record in plan["folds_detail"])
    loaded = json.loads(plan_path.read_text())
    assert loaded["fold_assignment_sha256"] == plan["fold_assignment_sha256"]
    assert episode_sha256(episodes) == plan["episodes_sha256"]


def test_merge_proposals_requires_exact_heldout_rows(tmp_path: Path) -> None:
    _episodes, proprio, plan_path, plan = _fixtures(tmp_path)
    reference_path = tmp_path / "reference.npz"
    row_count = 20
    shape = (row_count, 2)
    reference = {
        "manifest_sha256": np.asarray("a" * 64),
        "geometry": np.zeros((row_count, 2, 8), dtype=np.float16),
        "proposal_mask": np.zeros(shape, dtype=bool),
        "proposal_targets": np.zeros(shape, dtype=bool),
        "target_to_proposal": np.full(shape, -2, dtype=np.int8),
        "target_counts": np.zeros(row_count, dtype=np.int8),
        "matched_target_counts": np.zeros(row_count, dtype=np.int8),
        "proposal_counts": np.zeros(row_count, dtype=np.int8),
        "rows": np.arange(row_count),
    }
    np.savez(reference_path, **reference)
    shard_paths = {}
    for record in plan["folds_detail"]:
        fold = record["fold"]
        rows = np.concatenate(
            [
                np.flatnonzero(np.asarray([f"suite/{i:04d}" for i in range(10)])[..., None] == episode)
                for episode in []
            ]
        ) if False else np.asarray(
            [2 * int(episode.rsplit("/", 1)[1]) + frame for episode in record["heldout_episodes"] for frame in range(2)],
            dtype=np.int64,
        )
        shard_path = tmp_path / f"proposal_{fold}.npz"
        np.savez(
            shard_path,
            manifest_sha256=np.asarray("a" * 64),
            detector_checkpoint_sha256=np.asarray(f"{fold + 1:064d}"),
            oof=np.asarray(True, dtype=np.bool_),
            fold=np.asarray(fold, dtype=np.int16),
            fold_assignment_sha256=np.asarray(plan["fold_assignment_sha256"]),
            oof_plan_sha256=np.asarray(sha256_file(plan_path)),
            episodes_sha256=np.asarray(episode_sha256(record["heldout_episodes"])),
            rows=rows,
            geometry=np.full((len(rows), 2, 8), fold + 1, dtype=np.float16),
            proposal_mask=np.ones((len(rows), 2), dtype=bool),
            proposal_targets=np.zeros((len(rows), 2), dtype=bool),
            target_to_proposal=np.full((len(rows), 2), -2, dtype=np.int8),
            target_counts=np.ones(len(rows), dtype=np.int8),
            matched_target_counts=np.ones(len(rows), dtype=np.int8),
            proposal_counts=np.ones(len(rows), dtype=np.int8),
        )
        shard_paths[fold] = shard_path
    report_path = tmp_path / "merged_report.json"
    output_path = tmp_path / "merged.npz"
    report = merge_proposals(
        plan_path,
        proprio_path=proprio,
        reference_path=reference_path,
        shards_manifest=_shard_manifest(tmp_path, shard_paths),
        output_path=output_path,
        report_path=report_path,
    )
    assert report["status"] == "PASS"
    assert report["covered_rows"] == row_count
    merged = np.load(output_path)
    assert bool(merged["oof"])
    assert merged["geometry"].shape[0] == row_count


def _write_sidecar(
    path: Path,
    sample_ids: list[str],
    value: int,
    *,
    fold: int | None = None,
    oof_plan_sha256: str | None = None,
    fold_assignment_sha256: str | None = None,
    heldout_episodes: list[str] | None = None,
) -> None:
    path.mkdir()
    rows = len(sample_ids)
    arrays = {
        "progress_phase_probabilities.float16.npy": np.full((rows, 4), value, dtype=np.float16),
        "progress_role_probabilities.float16.npy": np.zeros((rows, 3, 17), dtype=np.float16),
        "progress_visual_slots.float16.npy": np.full((rows, 16, 2048), value, dtype=np.float16),
        "progress_geometry.float16.npy": np.full((rows, 16, 8), value, dtype=np.float16),
        "progress_slot_mask.bool.npy": np.ones((rows, 16), dtype=bool),
        "split_ids.uint8.npy": np.full(rows, 2 if fold is not None else 0, dtype=np.uint8),
    }
    for filename, array in arrays.items():
        np.save(path / filename, array, allow_pickle=False)
    (path / "sample_ids.json").write_text(json.dumps(sample_ids), encoding="utf-8")
    config = {
        "model": {
            "feature_dim": 2048,
            "belief_dim": 256,
            "geometry_dim": 8,
            "history": 8,
            "max_slots": 16,
            "dropout": 0.1,
        },
        "epochs": 20,
        "query_stride": 1,
        "episodes_per_step": 4,
        "learning_rate": 3e-4,
        "weight_decay": 1e-4,
        "seed": 17,
        "train_episodes": 6,
        "val_episodes": 2,
        "oof": True,
        "fold": fold,
        "fold_assignment_sha256": fold_assignment_sha256,
        "oof_plan_sha256": oof_plan_sha256,
        "train_episodes_sha256": "1" * 64,
        "validation_episodes_sha256": "2" * 64,
        "heldout_episodes_sha256": episode_sha256(heldout_episodes or []),
        "train_episode_names": [f"train/{index}" for index in range(6)],
        "validation_episode_names": [f"val/{index}" for index in range(2)],
        "heldout_episode_names": heldout_episodes or [],
    }
    (path / "progress_config.json").write_text(json.dumps(config), encoding="utf-8")
    normalization = {
        "proprio_mean": [0.0] * 8,
        "proprio_std": [1.0] * 8,
        "action_mean": [0.0] * 7,
        "action_std": [1.0] * 7,
        "geometry_mean": [0.0] * 8,
        "geometry_std": [1.0] * 8,
    }
    (path / "normalization.json").write_text(json.dumps(normalization), encoding="utf-8")
    (path / "report.json").write_text(
        json.dumps(
            {
                "status": "PASS",
                "schema": "object_progress_action_v3",
                "rows": rows,
                "progress_checkpoint_sha256": f"{value + 1:064d}",
                "oof": fold is not None,
                "fold": fold,
                "oof_plan_sha256": oof_plan_sha256,
                "fold_assignment_sha256": fold_assignment_sha256,
                "episode_split": 2 if fold is not None else None,
                "episode_count": len(heldout_episodes or []),
                "episodes_sha256": episode_sha256(heldout_episodes or []),
                "progress_config_sha256": sha256_file(path / "progress_config.json"),
                "normalization_sha256": sha256_file(path / "normalization.json"),
            }
        ),
        encoding="utf-8",
    )


def test_merge_sidecars_has_exact_sample_union(tmp_path: Path) -> None:
    _episodes, _proprio, plan_path, plan = _fixtures(tmp_path)
    reference = tmp_path / "reference_sidecar"
    reference_ids = [
        f"task_path/{index:04d}/demo_0/{frame}" for index in range(10) for frame in range(2)
    ]
    _write_sidecar(reference, reference_ids, 0)
    shard_paths = {}
    for record in plan["folds_detail"]:
        fold = record["fold"]
        ids = [
            f"task_path/{episode.rsplit('/', 1)[1]}/demo_0/{frame}"
            for episode in record["heldout_episodes"]
            for frame in range(2)
        ]
        shard_paths[fold] = tmp_path / f"sidecar_{fold}"
        _write_sidecar(
            shard_paths[fold],
            ids,
            fold + 1,
            fold=fold,
            oof_plan_sha256=sha256_file(plan_path),
            fold_assignment_sha256=plan["fold_assignment_sha256"],
            heldout_episodes=record["heldout_episodes"],
        )
    output = tmp_path / "merged_sidecar"
    report = merge_sidecars(
        plan_path,
        reference_dir=reference,
        shards_manifest=_shard_manifest(tmp_path, shard_paths),
        output_dir=output,
    )
    assert report["oof"] is True
    assert report["rows"] == len(reference_ids)
    assert json.loads((output / "sample_ids.json").read_text()) == reference_ids
    values = np.load(output / "progress_geometry.float16.npy", mmap_mode="r")
    assert np.all(values[0] > 0)
