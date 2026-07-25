"""Authenticated episode-grouped out-of-fold protocol and artifact merges."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from typing import Any

import numpy as np

OOF_FORMAT = "object_progress_oof_v1"
EPISODE_LIST_FORMAT = "object_progress_episode_list_v1"
DEFAULT_FOLDS = 5
DEFAULT_SEED = 17
RELEASE_EPISODES = 1443

PROPOSAL_ARRAYS = (
    "geometry",
    "proposal_mask",
    "proposal_targets",
    "target_to_proposal",
    "target_counts",
    "matched_target_counts",
    "proposal_counts",
)

SIDECAR_ARRAYS = {
    "progress_phase_probabilities": ("progress_phase_probabilities.float16.npy", np.float16),
    "progress_role_probabilities": ("progress_role_probabilities.float16.npy", np.float16),
    "progress_visual_slots": ("progress_visual_slots.float16.npy", np.float16),
    "progress_geometry": ("progress_geometry.float16.npy", np.float16),
    "progress_slot_mask": ("progress_slot_mask.bool.npy", np.bool_),
    "split_ids": ("split_ids.uint8.npy", np.uint8),
}


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(payload: Any) -> bytes:
    return (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode()


def episode_sha256(episodes: list[str] | tuple[str, ...]) -> str:
    return sha256_bytes(("\n".join(episodes) + "\n").encode())


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(canonical_json(payload))
    temporary.replace(path)


def load_episode_list(path: str | Path) -> list[str]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, list):
        episodes = payload
    elif isinstance(payload, dict) and isinstance(payload.get("episodes"), list):
        episodes = payload["episodes"]
    else:
        raise ValueError(f"Episode list must be a JSON list or object with episodes: {path}")
    if any(not isinstance(value, str) or not value for value in episodes):
        raise ValueError(f"Episode list contains an invalid episode: {path}")
    if len(set(episodes)) != len(episodes):
        raise ValueError(f"Episode list contains duplicate episodes: {path}")
    return list(episodes)


def write_episode_list(path: str | Path, episodes: list[str]) -> None:
    _write_json(
        Path(path),
        {
            "format": EPISODE_LIST_FORMAT,
            "episodes": episodes,
            "episodes_sha256": episode_sha256(episodes),
        },
    )


def _manifest_episodes(manifest: dict[str, Any]) -> list[str]:
    items = manifest.get("items")
    if not isinstance(items, list):
        raise ValueError("OOF manifest has no items list")
    episodes = []
    for index, item in enumerate(items):
        if not isinstance(item, dict) or item.get("training_eligible") is not True:
            continue
        episode = item.get("episode")
        if not isinstance(episode, str) or not episode:
            raise ValueError(f"OOF manifest item {index} has no episode identity")
        episodes.append(episode)
    if len(set(episodes)) != len(episodes):
        raise ValueError("OOF manifest has duplicate eligible episodes")
    if not episodes:
        raise ValueError("OOF manifest has no eligible episodes")
    return episodes


def _episode_rows(proprio: np.lib.npyio.NpzFile, episodes: list[str]) -> dict[str, np.ndarray]:
    names = [str(value) for value in proprio["episode_names"].tolist()]
    if len(names) != len(set(names)):
        raise ValueError("Proprio dataset has duplicate episode names")
    by_name = {name: index for index, name in enumerate(names)}
    unknown = sorted(set(episodes) - set(by_name))
    if unknown:
        raise ValueError(f"Episode list contains names absent from proprio dataset: {unknown[:3]}")
    episode_indices = np.asarray(proprio["episode_indices"])
    frame_indices = np.asarray(proprio["frame_indices"])
    result = {}
    for episode in episodes:
        rows = np.flatnonzero(episode_indices == by_name[episode]).astype(np.int64)
        if not len(rows) or not np.array_equal(rows, np.arange(rows[0], rows[-1] + 1)):
            raise ValueError(f"Rows for episode are not contiguous: {episode}")
        if not np.array_equal(frame_indices[rows], np.arange(len(rows), dtype=frame_indices.dtype)):
            raise ValueError(f"Frames for episode are not contiguous: {episode}")
        result[episode] = rows
    return result


def _ordered_rows(row_map: dict[str, np.ndarray], episodes: list[str]) -> np.ndarray:
    if not episodes:
        return np.empty(0, dtype=np.int64)
    return np.concatenate([row_map[episode] for episode in episodes]).astype(np.int64)


def _fold_assignment(episodes: list[str], *, seed: int, folds: int) -> dict[str, int]:
    ranked = sorted(
        episodes,
        key=lambda episode: hashlib.sha256(f"{seed}\0{episode}".encode()).hexdigest(),
    )
    return {episode: position % folds for position, episode in enumerate(ranked)}


def _plan_lists(episodes: list[str], assignment: dict[str, int], fold: int, folds: int) -> tuple[list[str], list[str], list[str]]:
    heldout = [episode for episode in episodes if assignment[episode] == fold]
    inner_fold = (fold + 1) % folds
    inner = [episode for episode in episodes if assignment[episode] == inner_fold]
    train = [
        episode for episode in episodes if assignment[episode] not in {fold, inner_fold}
    ]
    if set(train) | set(inner) | set(heldout) != set(episodes):
        raise ValueError(f"Fold {fold} does not partition the release")
    if set(train) & (set(inner) | set(heldout)) or set(inner) & set(heldout):
        raise ValueError(f"Fold {fold} has overlapping episode partitions")
    return train, inner, heldout


def build_plan(
    manifest_path: str | Path,
    output_path: str | Path,
    *,
    index_artifact: str | Path,
    proprio_path: str | Path | None = None,
    seed: int = DEFAULT_SEED,
    folds: int = DEFAULT_FOLDS,
    expected_episode_count: int | None = RELEASE_EPISODES,
) -> dict[str, Any]:
    if folds < 2:
        raise ValueError("OOF fold count must be at least 2")
    manifest_path = Path(manifest_path).expanduser().resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_sha256 = manifest.get("manifest_sha256")
    if not isinstance(manifest_sha256, str) or len(manifest_sha256) != 64:
        raise ValueError("OOF manifest must carry a SHA256 manifest_sha256")
    episodes = _manifest_episodes(manifest)
    if expected_episode_count is not None and len(episodes) != expected_episode_count:
        raise ValueError(
            f"OOF release must contain exactly {expected_episode_count} eligible episodes, got {len(episodes)}"
        )
    if proprio_path is not None:
        proprio_path = Path(proprio_path).expanduser().resolve()
        with np.load(proprio_path, allow_pickle=False) as proprio:
            if str(proprio["manifest_sha256"]) != manifest_sha256:
                raise ValueError("OOF proprio and manifest fingerprints differ")
            proprio_names = [str(value) for value in proprio["episode_names"].tolist()]
            if proprio_names != episodes:
                raise ValueError("OOF manifest episode order differs from proprio dataset")
            row_map = _episode_rows(proprio, episodes)
    else:
        row_map = None
    index_path = Path(index_artifact).expanduser().resolve()
    if index_path.is_dir():
        index_path = index_path / "report.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"OOF index artifact does not exist: {index_path}")
    index_sha256 = sha256_file(index_path)
    assignment = _fold_assignment(episodes, seed=seed, folds=folds)
    assignment_lines = [f"{episode}\t{assignment[episode]}" for episode in episodes]
    assignment_sha256 = sha256_bytes(("\n".join(assignment_lines) + "\n").encode())
    fold_records = []
    for fold in range(folds):
        train, inner, heldout = _plan_lists(episodes, assignment, fold, folds)
        record = {
            "fold": fold,
            "inner_validation_fold": (fold + 1) % folds,
            "train_episodes": train,
            "inner_validation_episodes": inner,
            "heldout_episodes": heldout,
            "train_episodes_sha256": episode_sha256(train),
            "inner_validation_episodes_sha256": episode_sha256(inner),
            "heldout_episodes_sha256": episode_sha256(heldout),
        }
        if row_map is not None:
            record.update(
                {
                    "train_rows": int(_ordered_rows(row_map, train).size),
                    "inner_validation_rows": int(_ordered_rows(row_map, inner).size),
                    "heldout_rows": int(_ordered_rows(row_map, heldout).size),
                }
            )
        fold_records.append(record)
    plan = {
        "format": OOF_FORMAT,
        "oof": True,
        "seed": seed,
        "folds": folds,
        "manifest_sha256": manifest_sha256,
        "manifest_path": str(manifest_path),
        "index_artifact_sha256": index_sha256,
        "episode_count": len(episodes),
        "episodes_sha256": episode_sha256(episodes),
        "fold_assignment_sha256": assignment_sha256,
        "episodes": episodes,
        "fold_assignment": [{"episode": episode, "fold": assignment[episode]} for episode in episodes],
        "folds_detail": fold_records,
    }
    _write_json(Path(output_path), plan)
    return plan


def load_plan(path: str | Path) -> tuple[dict[str, Any], str]:
    path = Path(path).expanduser().resolve()
    plan = json.loads(path.read_text(encoding="utf-8"))
    if plan.get("format") != OOF_FORMAT or plan.get("oof") is not True:
        raise ValueError("OOF plan is not an authenticated object-progress OOF plan")
    required = ("seed", "folds", "manifest_sha256", "index_artifact_sha256", "fold_assignment_sha256", "episodes", "folds_detail")
    if any(name not in plan for name in required):
        raise ValueError("OOF plan is missing a required provenance field")
    episodes = plan["episodes"]
    if not isinstance(episodes, list) or len(episodes) != plan["episode_count"] or len(set(episodes)) != len(episodes):
        raise ValueError("OOF plan episode list is invalid")
    if plan.get("episodes_sha256") != episode_sha256(episodes):
        raise ValueError("OOF plan episode hash does not match")
    assignment = plan.get("fold_assignment")
    if not isinstance(assignment, list) or [row.get("episode") for row in assignment] != episodes:
        raise ValueError("OOF plan fold assignment order is invalid")
    lines = []
    for row in assignment:
        if (
            set(row) != {"episode", "fold"}
            or row["episode"] not in set(episodes)
            or not isinstance(row["fold"], int)
            or isinstance(row["fold"], bool)
            or not 0 <= row["fold"] < plan["folds"]
        ):
            raise ValueError("OOF plan fold assignment row is invalid")
        lines.append(f"{row['episode']}\t{row['fold']}")
    if sha256_bytes(("\n".join(lines) + "\n").encode()) != plan["fold_assignment_sha256"]:
        raise ValueError("OOF plan fold assignment hash does not match")
    if len(plan["folds_detail"]) != plan["folds"]:
        raise ValueError("OOF plan fold detail count differs from folds")
    recomputed_assignment = _fold_assignment(episodes, seed=plan["seed"], folds=plan["folds"])
    if assignment != [{"episode": episode, "fold": recomputed_assignment[episode]} for episode in episodes]:
        raise ValueError("OOF plan fold assignment is not reproducible from seed and episode order")
    expected = set(episodes)
    for fold, record in enumerate(plan["folds_detail"]):
        if record.get("fold") != fold:
            raise ValueError("OOF plan fold detail order is invalid")
        groups = [record.get("train_episodes"), record.get("inner_validation_episodes"), record.get("heldout_episodes")]
        if any(not isinstance(group, list) for group in groups):
            raise ValueError("OOF plan fold episode groups are invalid")
        if set(groups[0]) | set(groups[1]) | set(groups[2]) != expected:
            raise ValueError("OOF plan fold groups do not cover the release")
        if set(groups[0]) & (set(groups[1]) | set(groups[2])) or set(groups[1]) & set(groups[2]):
            raise ValueError("OOF plan fold groups overlap")
        expected_groups = _plan_lists(episodes, recomputed_assignment, fold, plan["folds"])
        if tuple(groups) != expected_groups:
            raise ValueError("OOF plan fold detail differs from its deterministic assignment")
        for group, field in zip(groups, ("train", "inner_validation", "heldout"), strict=True):
            if record[f"{field}_episodes_sha256"] != episode_sha256(group):
                raise ValueError(f"OOF plan {field} episode hash does not match")
    return plan, sha256_file(path)


def build_fold_index(
    plan_path: str | Path,
    *,
    base_index_dir: str | Path,
    proprio_path: str | Path,
    fold: int,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Clone the authenticated query index with episode-grouped OOF split IDs."""

    plan, plan_sha256 = load_plan(plan_path)
    if fold < 0 or fold >= int(plan["folds"]):
        raise ValueError(f"OOF fold must be in [0, {int(plan['folds'])})")
    base_index_dir = Path(base_index_dir).expanduser().resolve()
    if (base_index_dir / "report.json").is_file():
        base_report_path = base_index_dir / "report.json"
    else:
        base_report_path = base_index_dir
        base_index_dir = base_report_path.parent
    base_report = json.loads(base_report_path.read_text(encoding="utf-8"))
    if base_report.get("status") != "PASS" or base_report.get("format_version") != "progress_query_index_v2":
        raise ValueError("Base progress-query index is not a released v2 artifact")
    with np.load(proprio_path, allow_pickle=False) as proprio:
        episode_names = [str(value) for value in proprio["episode_names"].tolist()]
        if episode_names != plan["episodes"]:
            raise ValueError("OOF plan and proprio episode order differ")
        episode_indices = np.asarray(proprio["episode_indices"], dtype=np.int64)
        manifest_sha256 = str(proprio["manifest_sha256"])
    if manifest_sha256 != plan["manifest_sha256"]:
        raise ValueError("OOF plan and proprio manifest fingerprints differ")
    source_rows = np.load(base_index_dir / "source_rows.int64.npy", mmap_mode="r", allow_pickle=False)
    split_ids = np.empty(len(source_rows), dtype=np.uint8)
    assignment = {row["episode"]: int(row["fold"]) for row in plan["fold_assignment"]}
    detail = plan["folds_detail"][fold]
    train = set(detail["train_episodes"])
    inner = set(detail["inner_validation_episodes"])
    heldout = set(detail["heldout_episodes"])
    if train & inner or train & heldout or inner & heldout or train | inner | heldout != set(plan["episodes"]):
        raise ValueError("OOF fold episode groups do not partition the release")
    for start in range(0, len(source_rows), 1_000_000):
        rows = np.asarray(source_rows[start : start + 1_000_000], dtype=np.int64)
        episode_ids = episode_indices[rows]
        names = np.asarray([episode_names[int(value)] for value in episode_ids], dtype=object)
        if np.any(np.isin(names, list(train))):
            train_mask = np.isin(names, list(train))
        else:
            train_mask = np.zeros(len(rows), dtype=bool)
        inner_mask = np.isin(names, list(inner))
        heldout_mask = np.isin(names, list(heldout))
        if np.any(train_mask & (inner_mask | heldout_mask)) or np.any(inner_mask & heldout_mask):
            raise ValueError("OOF source rows overlap fold groups")
        if not np.all(train_mask | inner_mask | heldout_mask):
            raise ValueError("OOF source rows contain an episode outside the plan")
        split_ids[start : start + len(rows)] = np.select(
            (train_mask, inner_mask, heldout_mask), (0, 1, 2), default=255
        ).astype(np.uint8)
    if np.any(split_ids > 2):
        raise ValueError("OOF split index contains an invalid split ID")
    output_dir = Path(output_dir).expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(f"OOF split index output already exists: {output_dir}")
    output_dir.mkdir(parents=True)
    for path in base_index_dir.iterdir():
        if path.name in {"report.json", "split_ids.uint8.npy"}:
            continue
        if path.is_file():
            shutil.copy2(path, output_dir / path.name)
    np.save(output_dir / "split_ids.uint8.npy", split_ids, allow_pickle=False)
    report = dict(base_report)
    report.update(
        {
            "oof": True,
            "oof_plan_sha256": plan_sha256,
            "fold": fold,
            "fold_assignment_sha256": plan["fold_assignment_sha256"],
            "base_index_report_sha256": sha256_file(base_report_path),
        }
    )
    split_record = dict(report["files"]["split_ids.uint8.npy"])
    split_record.update(
        {
            "sha256": sha256_file(output_dir / "split_ids.uint8.npy"),
            "shape": list(split_ids.shape),
            "dtype": np.dtype(np.uint8).name,
        }
    )
    report["files"] = dict(report["files"])
    report["files"]["split_ids.uint8.npy"] = split_record
    _write_json(output_dir / "report.json", report)
    return report


def _fold_shards(path: str | Path, folds: int) -> dict[int, Path]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("OOF shard manifest must be a JSON object mapping fold to path")
    result = {}
    for fold in range(folds):
        value = payload.get(str(fold), payload.get(fold))
        if not isinstance(value, str):
            raise ValueError(f"OOF shard manifest has no path for fold {fold}")
        shard = Path(value).expanduser().resolve()
        if not shard.exists():
            raise FileNotFoundError(f"OOF shard does not exist: {shard}")
        result[fold] = shard
    return result


def _expected_fold_rows(plan: dict[str, Any], fold: int, row_map: dict[str, np.ndarray]) -> np.ndarray:
    detail = plan["folds_detail"][fold]
    return _ordered_rows(row_map, detail["heldout_episodes"])


def merge_proposals(
    plan_path: str | Path,
    *,
    proprio_path: str | Path,
    reference_path: str | Path,
    shards_manifest: str | Path,
    output_path: str | Path,
    report_path: str | Path,
) -> dict[str, Any]:
    plan, plan_sha256 = load_plan(plan_path)
    with np.load(proprio_path, allow_pickle=False) as proprio:
        row_map = _episode_rows(proprio, plan["episodes"])
        row_count = len(proprio["labels"])
        manifest_sha256 = str(proprio["manifest_sha256"])
    if manifest_sha256 != plan["manifest_sha256"]:
        raise ValueError("OOF proposal merge manifest differs")
    with np.load(reference_path, allow_pickle=False) as reference:
        if str(reference["manifest_sha256"]) != manifest_sha256:
            raise ValueError("Reference proposal manifest differs")
        reference_files = set(reference.files)
        missing = set(PROPOSAL_ARRAYS) - reference_files
        if missing:
            raise ValueError(f"Reference proposal is missing arrays: {sorted(missing)}")
        output_arrays = {
            name: np.zeros_like(reference[name]) for name in PROPOSAL_ARRAYS
        }
        metadata = {
            name: reference[name]
            for name in reference.files
            if name not in set(PROPOSAL_ARRAYS) | {"rows"}
        }
    if any(array.shape[0] != row_count for array in output_arrays.values()):
        raise ValueError("Reference proposal row count differs from proprio rows")
    covered = np.zeros(row_count, dtype=bool)
    fold_shards = _fold_shards(shards_manifest, int(plan["folds"]))
    fold_records = []
    for fold, shard_path in fold_shards.items():
        expected_rows = _expected_fold_rows(plan, fold, row_map)
        with np.load(shard_path, allow_pickle=False) as shard:
            if str(shard["manifest_sha256"]) != manifest_sha256:
                raise ValueError(f"Fold {fold} proposal manifest differs")
            if (
                "oof" not in shard.files
                or not bool(shard["oof"])
                or "fold" not in shard.files
                or int(shard["fold"]) != fold
                or "fold_assignment_sha256" not in shard.files
                or str(shard["fold_assignment_sha256"]) != plan["fold_assignment_sha256"]
                or "oof_plan_sha256" not in shard.files
                or str(shard["oof_plan_sha256"]) != plan_sha256
                or "episodes_sha256" not in shard.files
                or str(shard["episodes_sha256"])
                != episode_sha256(plan["folds_detail"][fold]["heldout_episodes"])
            ):
                raise ValueError(f"Fold {fold} proposal provenance differs from the OOF plan")
            rows = np.asarray(shard["rows"], dtype=np.int64)
            if len(rows) != len(np.unique(rows)) or not np.array_equal(np.sort(rows), np.sort(expected_rows)):
                raise ValueError(f"Fold {fold} proposal rows do not exactly match heldout rows")
            if np.any(covered[rows]):
                raise ValueError(f"Fold {fold} proposal rows overlap a prior fold")
            for name in PROPOSAL_ARRAYS:
                if name not in shard.files or shard[name].shape != (len(rows), *output_arrays[name].shape[1:]):
                    raise ValueError(f"Fold {fold} proposal array {name} has an invalid shape")
                output_arrays[name][rows] = shard[name]
            covered[rows] = True
            checkpoint_sha256 = str(shard["detector_checkpoint_sha256"]) if "detector_checkpoint_sha256" in shard else None
            fold_records.append(
                {
                    "fold": fold,
                    "shard": str(shard_path),
                    "shard_sha256": sha256_file(shard_path),
                    "rows": len(rows),
                    "episodes": len(plan["folds_detail"][fold]["heldout_episodes"]),
                    "detector_checkpoint_sha256": checkpoint_sha256,
                }
            )
    if not np.all(covered):
        raise ValueError(f"OOF proposal merge has {int((~covered).sum())} missing rows")
    metadata.update(
        {
            "manifest_sha256": np.asarray(manifest_sha256),
            "rows": np.arange(row_count, dtype=np.int64),
            "oof": np.asarray(True, dtype=np.bool_),
            "fold_assignment_sha256": np.asarray(plan["fold_assignment_sha256"]),
            "oof_plan_sha256": np.asarray(plan_sha256),
        }
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **metadata, **output_arrays)
    temporary.replace(output_path)
    report = {
        "format": OOF_FORMAT,
        "oof": True,
        "status": "PASS",
        "manifest_sha256": manifest_sha256,
        "oof_plan_sha256": plan_sha256,
        "fold_assignment_sha256": plan["fold_assignment_sha256"],
        "rows": row_count,
        "covered_rows": int(covered.sum()),
        "missing_rows": int((~covered).sum()),
        "duplicate_rows": 0,
        "folds": fold_records,
        "detector_checkpoint_hashes": [record["detector_checkpoint_sha256"] for record in fold_records],
        "output_sha256": sha256_file(output_path),
    }
    _write_json(Path(report_path), report)
    return report


def _sidecar_report(path: Path) -> dict[str, Any]:
    report = json.loads((path / "report.json").read_text(encoding="utf-8"))
    if report.get("status") != "PASS" or report.get("schema") != "object_progress_action_v3":
        raise ValueError(f"Fold sidecar is not a released action sidecar: {path}")
    return report


def merge_sidecars(
    plan_path: str | Path,
    *,
    reference_dir: str | Path,
    shards_manifest: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    plan, plan_sha256 = load_plan(plan_path)
    reference_dir = Path(reference_dir).expanduser().resolve()
    reference_report = _sidecar_report(reference_dir)
    reference_ids = json.loads((reference_dir / "sample_ids.json").read_text(encoding="utf-8"))
    if not isinstance(reference_ids, list) or len(reference_ids) != reference_report["rows"]:
        raise ValueError("Reference sidecar sample IDs are invalid")
    if len(reference_ids) != len(set(reference_ids)):
        raise ValueError("Reference sidecar sample IDs are duplicated")
    reference_positions = {sample_id: row for row, sample_id in enumerate(reference_ids)}
    fold_shards = _fold_shards(shards_manifest, int(plan["folds"]))
    output_arrays = {}
    for name, (filename, dtype) in SIDECAR_ARRAYS.items():
        reference_array = np.load(reference_dir / filename, mmap_mode="r", allow_pickle=False)
        output_arrays[name] = np.asarray(reference_array).copy() if name == "split_ids" else np.empty_like(reference_array)
    covered = np.zeros(len(reference_ids), dtype=bool)
    checkpoint_hashes = []
    config_hashes = []
    normalization_hashes = []
    fold_records = []
    for fold, shard_dir in fold_shards.items():
        report = _sidecar_report(shard_dir)
        if report.get("oof") is not True or report.get("fold") != fold:
            raise ValueError(f"Fold {fold} sidecar is not bound to its OOF fold")
        if report.get("oof_plan_sha256") != plan_sha256:
            raise ValueError(f"Fold {fold} sidecar is bound to a different OOF plan")
        expected_episodes = plan["folds_detail"][fold]["heldout_episodes"]
        if (
            report.get("fold_assignment_sha256") != plan["fold_assignment_sha256"]
            or report.get("episode_split") != 2
            or report.get("episode_count") != len(expected_episodes)
            or report.get("episodes_sha256") != episode_sha256(expected_episodes)
        ):
            raise ValueError(f"Fold {fold} sidecar episode provenance differs from the OOF plan")
        sample_ids = json.loads((shard_dir / "sample_ids.json").read_text(encoding="utf-8"))
        if len(sample_ids) != report["rows"] or len(sample_ids) != len(set(sample_ids)):
            raise ValueError(f"Fold {fold} sidecar sample IDs are invalid")
        unknown = set(sample_ids) - set(reference_ids)
        if unknown:
            raise ValueError(f"Fold {fold} sidecar contains samples absent from reference")
        observed_episodes = {sample_id.rsplit("/", 1)[0] for sample_id in sample_ids}
        if observed_episodes != set(expected_episodes):
            raise ValueError(f"Fold {fold} sidecar does not exactly cover its heldout episodes")
        positions = np.asarray([reference_positions[sample_id] for sample_id in sample_ids], dtype=np.int64)
        if np.any(covered[positions]):
            raise ValueError(f"Fold {fold} sidecar overlaps a prior fold")
        for name, (filename, dtype) in SIDECAR_ARRAYS.items():
            values = np.load(shard_dir / filename, mmap_mode="r", allow_pickle=False)
            if values.shape[0] != len(sample_ids) or values.dtype != dtype:
                raise ValueError(f"Fold {fold} sidecar {name} shape or dtype differs")
            if name == "split_ids":
                if not np.all(values == 2):
                    raise ValueError(f"Fold {fold} sidecar contains a non-heldout split ID")
                continue
            output_arrays[name][positions] = values
        covered[positions] = True
        checkpoint_hash = report.get("progress_checkpoint_sha256")
        if not isinstance(checkpoint_hash, str) or len(checkpoint_hash) != 64:
            raise ValueError(f"Fold {fold} sidecar has no checkpoint SHA256")
        checkpoint_hashes.append(checkpoint_hash)
        config_hash = report.get("progress_config_sha256")
        normalization_hash = report.get("normalization_sha256")
        if not isinstance(config_hash, str) or len(config_hash) != 64:
            raise ValueError(f"Fold {fold} sidecar has no progress-config SHA256")
        if not isinstance(normalization_hash, str) or len(normalization_hash) != 64:
            raise ValueError(f"Fold {fold} sidecar has no normalization SHA256")
        config_hashes.append(config_hash)
        normalization_hashes.append(normalization_hash)
        fold_records.append(
            {
                "fold": fold,
                "sidecar": str(shard_dir),
                "sidecar_sha256": sha256_file(shard_dir / "report.json"),
                "rows": len(sample_ids),
                "episodes": len(plan["folds_detail"][fold]["heldout_episodes"]),
                "progress_checkpoint_sha256": checkpoint_hash,
            }
        )
    if not np.all(covered):
        raise ValueError(f"OOF sidecar merge has {int((~covered).sum())} missing sample IDs")
    output_dir = Path(output_dir).expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(f"OOF sidecar output already exists: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.building-", dir=output_dir.parent))
    try:
        for name, (filename, _dtype) in SIDECAR_ARRAYS.items():
            np.save(temporary / filename, output_arrays[name], allow_pickle=False)
        shutil.copy2(reference_dir / "normalization.json", temporary / "normalization.json")
        fold_configs = [
            json.loads((fold_shards[fold] / "progress_config.json").read_text(encoding="utf-8"))
            for fold in range(int(plan["folds"]))
        ]
        invariant_fields = (
            "model",
            "epochs",
            "query_stride",
            "episodes_per_step",
            "learning_rate",
            "weight_decay",
            "seed",
        )
        if any(
            any(config[field] != fold_configs[0][field] for field in invariant_fields)
            for config in fold_configs[1:]
        ):
            raise ValueError("OOF fold progress configs differ on model or training hyperparameters")
        bundle_config = {
            **{field: fold_configs[0][field] for field in invariant_fields},
            "oof": True,
            "folds": int(plan["folds"]),
            "fold_assignment_sha256": plan["fold_assignment_sha256"],
            "oof_plan_sha256": plan_sha256,
            "fold_progress_config_sha256": config_hashes,
            "fold_normalization_sha256": normalization_hashes,
            "normalization_scope": "fold_train_only",
        }
        _write_json(temporary / "progress_config.json", bundle_config)
        (temporary / "sample_ids.json").write_text(json.dumps(reference_ids), encoding="utf-8")
        records = {}
        for name, (filename, dtype) in SIDECAR_ARRAYS.items():
            records[name] = {
                "filename": filename,
                "sha256": sha256_file(temporary / filename),
                "shape": list(output_arrays[name].shape),
                "dtype": np.dtype(dtype).name,
            }
        checkpoint_bundle_sha256 = sha256_bytes(canonical_json(sorted(checkpoint_hashes)))
        report = {
            **reference_report,
            "status": "PASS",
            "oof": True,
            "rows": len(reference_ids),
            "fold_assignment_sha256": plan["fold_assignment_sha256"],
            "oof_plan_sha256": plan_sha256,
            "oof_checkpoint_hashes": checkpoint_hashes,
            "progress_checkpoint_sha256": checkpoint_bundle_sha256,
            "progress_config_sha256": sha256_file(temporary / "progress_config.json"),
            "normalization_sha256": sha256_file(temporary / "normalization.json"),
            "folds": fold_records,
            "sample_ids": {
                "filename": "sample_ids.json",
                "rows": len(reference_ids),
                "sha256": sha256_file(temporary / "sample_ids.json"),
            },
            "arrays": records,
        }
        _write_json(temporary / "report.json", report)
        temporary.replace(output_dir)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return report


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    plan_parser = subparsers.add_parser("plan")
    plan_parser.add_argument("--manifest", type=Path, required=True)
    plan_parser.add_argument("--proprio-dataset", type=Path)
    plan_parser.add_argument("--index-artifact", type=Path, required=True)
    plan_parser.add_argument("--output-plan", type=Path, required=True)
    plan_parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    plan_parser.add_argument("--folds", type=int, default=DEFAULT_FOLDS)
    plan_parser.add_argument("--expected-episodes", type=int, default=RELEASE_EPISODES)
    merge_parser = subparsers.add_parser("merge-proposals")
    merge_parser.add_argument("--plan", type=Path, required=True)
    merge_parser.add_argument("--proprio-dataset", type=Path, required=True)
    merge_parser.add_argument("--reference-proposals", type=Path, required=True)
    merge_parser.add_argument("--shards", type=Path, required=True)
    merge_parser.add_argument("--output-dataset", type=Path, required=True)
    merge_parser.add_argument("--output-report", type=Path, required=True)
    split_parser = subparsers.add_parser("split-index")
    split_parser.add_argument("--plan", type=Path, required=True)
    split_parser.add_argument("--base-index", type=Path, required=True)
    split_parser.add_argument("--proprio-dataset", type=Path, required=True)
    split_parser.add_argument("--fold", type=int, required=True)
    split_parser.add_argument("--output-dir", type=Path, required=True)
    sidecar_parser = subparsers.add_parser("merge-sidecars")
    sidecar_parser.add_argument("--plan", type=Path, required=True)
    sidecar_parser.add_argument("--reference-sidecar", type=Path, required=True)
    sidecar_parser.add_argument("--shards", type=Path, required=True)
    sidecar_parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "plan":
        plan = build_plan(
            args.manifest,
            args.output_plan,
            index_artifact=args.index_artifact,
            proprio_path=args.proprio_dataset,
            seed=args.seed,
            folds=args.folds,
            expected_episode_count=args.expected_episodes,
        )
        print(json.dumps(plan, indent=2, sort_keys=True))
    elif args.command == "merge-proposals":
        print(json.dumps(merge_proposals(
            args.plan,
            proprio_path=args.proprio_dataset,
            reference_path=args.reference_proposals,
            shards_manifest=args.shards,
            output_path=args.output_dataset,
            report_path=args.output_report,
        ), indent=2, sort_keys=True))
    elif args.command == "merge-sidecars":
        print(json.dumps(merge_sidecars(
            args.plan,
            reference_dir=args.reference_sidecar,
            shards_manifest=args.shards,
            output_dir=args.output_dir,
        ), indent=2, sort_keys=True))
    else:
        print(json.dumps(build_fold_index(
            args.plan,
            base_index_dir=args.base_index,
            proprio_path=args.proprio_dataset,
            fold=args.fold,
            output_dir=args.output_dir,
        ), indent=2, sort_keys=True))


if __name__ == "__main__":
    _main()
