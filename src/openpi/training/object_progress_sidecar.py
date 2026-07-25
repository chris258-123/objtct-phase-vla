"""Authenticated action-training sidecar for unified object-progress conditioning."""

from __future__ import annotations

from collections.abc import Iterable
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Literal

import numpy as np

from openpi.training.progress_sidecar import validate_annotation_approval_report

SCHEMA = "object_progress_action_v3"
ORIENTATION = "training_horizontal_flip"
SOURCE_VIEW_NAMES = ("agentview_rgb", "eye_in_hand_rgb")
OPENPI_VIEW_NAMES = ("base_0_rgb", "left_wrist_0_rgb")
VIEW_MAPPING = dict(zip(OPENPI_VIEW_NAMES, SOURCE_VIEW_NAMES, strict=True))
HUMAN_FINALIZATION_FORMAT = "phase_manual_annotation_finalization_report_v1"
PROGRESS_QUERY_INDEX_FORMAT = "progress_query_index_v2"
ACTION_HORIZON = 10
FLIP_CONTRACT = {
    "applied": True,
    "axis": "horizontal",
    "views": ["base_0_rgb", "left_wrist_0_rgb"],
    "includes_history": True,
    "stage": "before_openpi_image_preprocessing",
}
SOURCE_FINGERPRINT_KEYS = {
    "index_report",
    "language_features",
    "learned_slots",
    "learned_slots_report",
    "proprio",
    "sidecar_report",
    "tracked_slots",
    "visual_features",
    "visual_features_summary",
}

ObjectProgressSplit = Literal["train", "validation", "test"]
SPLIT_IDS: dict[ObjectProgressSplit, int] = {"train": 0, "validation": 1, "test": 2}

ARRAY_SPECS = {
    "progress_phase_probabilities": (
        "progress_phase_probabilities.float16.npy",
        np.dtype(np.float16),
        (4,),
    ),
    "progress_role_probabilities": (
        "progress_role_probabilities.float16.npy",
        np.dtype(np.float16),
        (3, 17),
    ),
    "progress_visual_slots": (
        "progress_visual_slots.float16.npy",
        np.dtype(np.float16),
        (16, 2048),
    ),
    "progress_geometry": ("progress_geometry.float16.npy", np.dtype(np.float16), (16, 8)),
    "progress_slot_mask": ("progress_slot_mask.bool.npy", np.dtype(np.bool_), (16,)),
    "split_ids": ("split_ids.uint8.npy", np.dtype(np.uint8), ()),
}

_OBSERVATION_FIELDS = tuple(name for name in ARRAY_SPECS if name != "split_ids")
_SHA256 = re.compile(r"[0-9a-f]{64}")


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require_sha256(value: object, field: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"Object-progress sidecar {field} must be a lowercase SHA256")
    return value


def resolve_query_stride(checkpoint_stride: object, requested_stride: object | None) -> int:
    if not isinstance(checkpoint_stride, int) or isinstance(checkpoint_stride, bool) or checkpoint_stride <= 0:
        raise ValueError("Progress checkpoint has no valid query stride")
    if requested_stride is not None and requested_stride != checkpoint_stride:
        raise ValueError(
            f"--query-stride must equal the checkpoint stride exactly: {requested_stride} != {checkpoint_stride}"
        )
    return checkpoint_stride


def _read_json_object(path: Path, field: str) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{field} must contain a JSON object")
    return payload


def validate_orientation_source_report(path: str | Path, field: str) -> str:
    report_path = Path(path).expanduser().resolve()
    report = _read_json_object(report_path, field)
    if (
        report.get("status") != "PASS"
        or report.get("orientation") != ORIENTATION
        or report.get("flip_contract") != FLIP_CONTRACT
        or report.get("future_frame_inputs") is not False
        or report.get("source_views") != list(SOURCE_VIEW_NAMES)
        or report.get("openpi_views") != list(OPENPI_VIEW_NAMES)
        or report.get("view_mapping") != VIEW_MAPPING
    ):
        raise ValueError(f"{field} does not authenticate the released causal flip contract")
    return file_sha256(report_path)


def validate_human_finalization_report(path: str | Path) -> str:
    """Authenticate the independent 113-item human annotation release gate."""

    report_path = Path(path).expanduser().resolve()
    report = _read_json_object(report_path, "Human finalization report")
    if report.get("format") != HUMAN_FINALIZATION_FORMAT:
        raise ValueError(f"Human finalization report format must be {HUMAN_FINALIZATION_FORMAT!r}")
    if report.get("total") != 113 or report.get("complete") is not True:
        raise ValueError("Human finalization report must be complete with total=113")
    counts = report.get("counts")
    if (
        not isinstance(counts, dict)
        or set(counts) != {"unstarted", "draft", "completed", "excluded"}
        or counts.get("unstarted") != 0
        or counts.get("draft") != 0
        or not isinstance(counts.get("completed"), int)
        or isinstance(counts.get("completed"), bool)
        or not isinstance(counts.get("excluded"), int)
        or isinstance(counts.get("excluded"), bool)
        or counts["completed"] < 0
        or counts["excluded"] < 0
        or counts["completed"] + counts["excluded"] != 113
    ):
        raise ValueError("Human finalization counts must close 113 items with no unstarted or draft rows")
    items = report.get("items")
    if not isinstance(items, list) or len(items) != 113:
        raise ValueError("Human finalization report must contain exactly 113 items")
    episodes: set[str] = set()
    observed_counts = {"completed": 0, "excluded": 0}
    for row, item in enumerate(items):
        if not isinstance(item, dict) or set(item) != {"episode", "status", "output", "sha256"}:
            raise ValueError(f"Human finalization item {row} violates the exact item schema")
        episode = item["episode"]
        status = item["status"]
        output = item["output"]
        if not isinstance(episode, str) or re.fullmatch(r"[^/]+/\d{4}", episode) is None or episode in episodes:
            raise ValueError(f"Human finalization item {row} has an invalid or duplicate episode")
        if status not in observed_counts:
            raise ValueError(f"Human finalization item {episode} has non-final status {status!r}")
        if not isinstance(output, str) or not output:
            raise ValueError(f"Human finalization item {episode} has no finalized output")
        output_path = Path(output).expanduser()
        if not output_path.is_absolute():
            output_path = report_path.parent / output_path
        output_path = output_path.resolve()
        if not output_path.is_file():
            raise ValueError(f"Human finalization output does not exist for {episode}: {output_path}")
        expected_sha256 = _require_sha256(item["sha256"], f"human item {episode}.sha256")
        if file_sha256(output_path) != expected_sha256:
            raise ValueError(f"Human finalization output hash mismatch for {episode}")
        output_payload = _read_json_object(output_path, f"Human finalization output {episode}")
        suite, episode_text = episode.split("/")
        expected_root = report_path.parent / ("decisions" if status == "excluded" else "annotations")
        if (
            not output_path.is_relative_to(expected_root)
            or output_path.parent.name != suite
            or output_path.name != f"episode_{episode_text}.json"
        ):
            raise ValueError(f"Human finalization output path identity mismatch for {episode}")
        if status == "excluded":
            if output_payload.get("format") != "phase_manual_exclusion_v1" or output_payload.get("episode") != episode:
                raise ValueError(f"Human exclusion output identity mismatch for {episode}")
        else:
            provenance = output_payload.get("provenance")
            if (
                output_payload.get("schema_version") != "2.2"
                or output_payload.get("episode_id") != int(episode_text)
                or not isinstance(provenance, dict)
                or provenance.get("pipeline_version") != "phase_manual_annotation_113_v1"
                or provenance.get("vlm_model") != "none_human_only"
            ):
                raise ValueError(f"Human annotation output identity/schema mismatch for {episode}")
        episodes.add(episode)
        observed_counts[status] += 1
    if observed_counts != {"completed": counts["completed"], "excluded": counts["excluded"]}:
        raise ValueError("Human finalization item statuses disagree with counts")
    return file_sha256(report_path)


def _validate_progress_config(payload: dict[str, Any], query_stride: int) -> None:
    base_keys = {
        "model",
        "epochs",
        "query_stride",
        "episodes_per_step",
        "learning_rate",
        "weight_decay",
        "seed",
        "train_episodes",
        "val_episodes",
    }
    fold_keys = base_keys | {
        "oof",
        "fold",
        "fold_assignment_sha256",
        "oof_plan_sha256",
        "train_episodes_sha256",
        "validation_episodes_sha256",
        "heldout_episodes_sha256",
        "train_episode_names",
        "validation_episode_names",
        "heldout_episode_names",
    }
    bundle_keys = {
        "model",
        "epochs",
        "query_stride",
        "episodes_per_step",
        "learning_rate",
        "weight_decay",
        "seed",
        "oof",
        "folds",
        "fold_assignment_sha256",
        "oof_plan_sha256",
        "fold_progress_config_sha256",
        "fold_normalization_sha256",
        "normalization_scope",
    }
    keys = set(payload)
    if keys not in (base_keys, fold_keys, bundle_keys) or payload.get("query_stride") != query_stride:
        raise ValueError("Object-progress progress_config.json violates the released run contract")
    if keys == fold_keys:
        if (
            payload.get("oof") is not True
            or not isinstance(payload.get("fold"), int)
            or not 0 <= payload["fold"] < 5
            or any(
                not isinstance(payload.get(name), str) or _SHA256.fullmatch(payload[name]) is None
                for name in (
                    "fold_assignment_sha256",
                    "oof_plan_sha256",
                    "train_episodes_sha256",
                    "validation_episodes_sha256",
                    "heldout_episodes_sha256",
                )
            )
        ):
            raise ValueError("Object-progress OOF fold config has invalid provenance")
        for name, count_name in (
            ("train_episode_names", "train_episodes"),
            ("validation_episode_names", "val_episodes"),
            ("heldout_episode_names", None),
        ):
            values = payload.get(name)
            if not isinstance(values, list) or not values or len(values) != len(set(values)):
                raise ValueError(f"Object-progress OOF fold config {name} is invalid")
            if count_name is not None and len(values) != payload[count_name]:
                raise ValueError(f"Object-progress OOF fold config {name} count differs")
    elif keys == bundle_keys:
        hashes = payload.get("fold_progress_config_sha256")
        normalizations = payload.get("fold_normalization_sha256")
        if (
            payload.get("oof") is not True
            or payload.get("folds") != 5
            or payload.get("normalization_scope") != "fold_train_only"
            or any(
                not isinstance(payload.get(name), str) or _SHA256.fullmatch(payload[name]) is None
                for name in ("fold_assignment_sha256", "oof_plan_sha256")
            )
            or not isinstance(hashes, list)
            or not isinstance(normalizations, list)
            or len(hashes) != 5
            or len(normalizations) != 5
            or any(not isinstance(value, str) or _SHA256.fullmatch(value) is None for value in hashes + normalizations)
        ):
            raise ValueError("Object-progress OOF bundle config has invalid provenance")
    model = payload.get("model")
    if not isinstance(model, dict) or set(model) != {
        "feature_dim",
        "belief_dim",
        "geometry_dim",
        "history",
        "max_slots",
        "dropout",
    }:
        raise ValueError("Object-progress progress_config.json has an invalid model contract")
    if (
        model.get("feature_dim") != 2048
        or model.get("belief_dim") != 256
        or model.get("geometry_dim") != 8
        or model.get("history") != 8
        or model.get("max_slots") != 16
        or not isinstance(model.get("dropout"), int | float)
        or isinstance(model.get("dropout"), bool)
        or not 0 <= model["dropout"] < 1
    ):
        raise ValueError("Object-progress progress_config.json model dimensions are incompatible")
    positive_ints = ("epochs", "episodes_per_step")
    if keys != bundle_keys:
        positive_ints += ("train_episodes", "val_episodes")
    if any(
        not isinstance(payload[name], int) or isinstance(payload[name], bool) or payload[name] <= 0
        for name in positive_ints
    ):
        raise ValueError("Object-progress progress_config.json has invalid positive integer fields")
    if not isinstance(payload["seed"], int) or isinstance(payload["seed"], bool):
        raise ValueError("Object-progress progress_config.json seed must be an integer")
    for name in ("learning_rate", "weight_decay"):
        value = payload[name]
        if not isinstance(value, int | float) or isinstance(value, bool) or not np.isfinite(value) or value < 0:
            raise ValueError(f"Object-progress progress_config.json {name} is invalid")


def _validate_normalization(payload: dict[str, Any]) -> None:
    shapes = {
        "proprio_mean": (8,),
        "proprio_std": (8,),
        "action_mean": (7,),
        "action_std": (7,),
        "geometry_mean": (8,),
        "geometry_std": (8,),
    }
    if set(payload) != set(shapes):
        raise ValueError("Object-progress normalization.json fields violate the released contract")
    for name, shape in shapes.items():
        value = np.asarray(payload[name])
        if value.shape != shape or value.dtype.kind not in "fiu" or not np.all(np.isfinite(value)):
            raise ValueError(f"Object-progress normalization.json {name} violates {shape} finite contract")
        if name.endswith("_std") and np.any(value <= 0):
            raise ValueError(f"Object-progress normalization.json {name} must be positive")


class ObjectProgressSidecar:
    """Read-only, mmap-backed object-progress observations keyed by action sample ID."""

    def __init__(
        self,
        directory: str | Path,
        *,
        manifest_sha256: str | None = None,
        progress_checkpoint_sha256: str | None = None,
        normalization_sha256: str | None = None,
        progress_config_sha256: str | None = None,
        annotation_approval_report: str | Path,
        progress_query_index_report: str | Path,
    ) -> None:
        self.directory = Path(directory).expanduser().resolve()
        self.report = _read_json_object(self.directory / "report.json", "Object-progress sidecar report")
        if self.report.get("status") != "PASS":
            raise ValueError(f"Object-progress sidecar is not released: {self.report.get('status')!r}")
        if self.report.get("schema") != SCHEMA:
            raise ValueError(f"Unsupported object-progress sidecar schema: {self.report.get('schema')!r}")
        if self.report.get("orientation") != ORIENTATION:
            raise ValueError(f"Object-progress sidecar orientation must be {ORIENTATION!r}")
        if self.report.get("flip_contract") != FLIP_CONTRACT:
            raise ValueError("Object-progress sidecar flip contract mismatch")
        if (
            self.report.get("source_views") != list(SOURCE_VIEW_NAMES)
            or self.report.get("openpi_views") != list(OPENPI_VIEW_NAMES)
            or self.report.get("view_mapping") != VIEW_MAPPING
        ):
            raise ValueError("Object-progress sidecar view mapping mismatch")
        if self.report.get("causal_episode_traversal") is not True:
            raise ValueError("Object-progress sidecar must use causal episode traversal")
        if self.report.get("future_frame_inputs") is not False:
            raise ValueError("Object-progress sidecar must explicitly exclude future-frame inputs")
        if self.report.get("action_horizon") != ACTION_HORIZON:
            raise ValueError(f"Object-progress sidecar action_horizon must be {ACTION_HORIZON}")
        query_stride = self.report.get("query_stride")
        if not isinstance(query_stride, int) or isinstance(query_stride, bool) or query_stride <= 0:
            raise ValueError("Object-progress sidecar query_stride must be a positive integer")
        self.query_stride = query_stride

        rows = self.report.get("rows")
        if not isinstance(rows, int) or isinstance(rows, bool) or rows <= 0:
            raise ValueError("Object-progress sidecar rows must be a positive integer")
        expected_hashes = {
            "manifest_sha256": manifest_sha256,
            "progress_checkpoint_sha256": progress_checkpoint_sha256,
            "normalization_sha256": normalization_sha256,
            "progress_config_sha256": progress_config_sha256,
            "annotation_approval_report_sha256": None,
            "progress_query_index_report_sha256": None,
            "libero_plus_index_sha256": None,
            "libero_plus_index_source_fingerprint": None,
        }
        for field, expected in expected_hashes.items():
            actual = _require_sha256(self.report.get(field), field)
            if expected is not None and actual != _require_sha256(expected, f"expected {field}"):
                raise ValueError(f"Object-progress sidecar {field} mismatch")

        approval_sha256 = validate_annotation_approval_report(annotation_approval_report)
        if self.report["annotation_approval_report_sha256"] != approval_sha256:
            raise ValueError("Object-progress sidecar annotation approval report SHA256 mismatch")
        query_report_path = Path(progress_query_index_report).expanduser().resolve()
        query_report_sha256 = file_sha256(query_report_path)
        if self.report["progress_query_index_report_sha256"] != query_report_sha256:
            raise ValueError("Object-progress sidecar progress-query index report SHA256 mismatch")
        query_report = _read_json_object(query_report_path, "Progress-query index report")
        if (
            query_report.get("status") != "PASS"
            or query_report.get("format_version") != PROGRESS_QUERY_INDEX_FORMAT
            or query_report.get("future_frame_inputs") is not False
            or query_report.get("annotation_approval_report_sha256") != approval_sha256
            or query_report.get("manifest_sha256") != self.report["manifest_sha256"]
        ):
            raise ValueError("Progress-query index report is not bound to the same approved release")

        source_fingerprints = self.report.get("source_fingerprints")
        checkpoint_fingerprints = self.report.get("checkpoint_source_fingerprints")
        if (
            not isinstance(source_fingerprints, dict)
            or set(source_fingerprints) != SOURCE_FINGERPRINT_KEYS
            or any(
                not isinstance(value, str) or _SHA256.fullmatch(value) is None for value in source_fingerprints.values()
            )
            or checkpoint_fingerprints != source_fingerprints
            or source_fingerprints["index_report"] != query_report_sha256
        ):
            raise ValueError("Object-progress sidecar source fingerprints violate the exact checkpoint contract")

        progress_config_path = self.directory / "progress_config.json"
        normalization_path = self.directory / "normalization.json"
        if file_sha256(progress_config_path) != self.report["progress_config_sha256"]:
            raise ValueError("Object-progress sidecar progress_config.json hash mismatch")
        if file_sha256(normalization_path) != self.report["normalization_sha256"]:
            raise ValueError("Object-progress sidecar normalization.json hash mismatch")
        _validate_progress_config(
            _read_json_object(progress_config_path, "Object-progress progress_config.json"),
            query_stride,
        )
        _validate_normalization(_read_json_object(normalization_path, "Object-progress normalization.json"))

        sample_path = self.directory / "sample_ids.json"
        sample_record = self.report.get("sample_ids")
        if not isinstance(sample_record, dict):
            raise ValueError("Object-progress sidecar report has no sample_ids record")
        if sample_record.get("filename") != sample_path.name or sample_record.get("rows") != rows:
            raise ValueError("Object-progress sidecar sample_ids record mismatch")
        if file_sha256(sample_path) != _require_sha256(sample_record.get("sha256"), "sample_ids.sha256"):
            raise ValueError("Object-progress sidecar sample_ids hash mismatch")
        sample_ids = json.loads(sample_path.read_text(encoding="utf-8"))
        if (
            not isinstance(sample_ids, list)
            or len(sample_ids) != rows
            or any(not isinstance(sample_id, str) or not sample_id for sample_id in sample_ids)
        ):
            raise ValueError("Object-progress sidecar sample IDs violate the row contract")
        if len(sample_ids) != len(set(sample_ids)):
            raise ValueError("Object-progress sidecar sample IDs are not unique")
        self.sample_ids = tuple(sample_ids)
        self.row_by_sample_id = {sample_id: row for row, sample_id in enumerate(self.sample_ids)}
        self._arrays: dict[str, np.ndarray] | None = None
        self._open_arrays()
        episode_splits: dict[str, int] = {}
        for row, sample_id in enumerate(self.sample_ids):
            try:
                episode, frame_text = sample_id.rsplit("/", 1)
                frame = int(frame_text)
            except (ValueError, TypeError) as error:
                raise ValueError(f"Object-progress sidecar sample ID is malformed: {sample_id!r}") from error
            if frame < 0 or frame_text != str(frame):
                raise ValueError(f"Object-progress sidecar sample ID is malformed: {sample_id!r}")
            split_id = int(self._open_arrays()["split_ids"][row])
            prior_split = episode_splits.setdefault(episode, split_id)
            if prior_split != split_id:
                raise ValueError(f"Object-progress episode spans multiple splits: {episode}")

    def validate_libero_plus_index(
        self,
        entries: Iterable[Any],
        *,
        index_sha256: str,
        source_fingerprint: str,
        action_horizon: int,
    ) -> None:
        """Prove that sidecar identities are the complete stride projection of represented episodes."""

        if self.report["libero_plus_index_sha256"] != _require_sha256(
            index_sha256, "expected libero_plus_index_sha256"
        ):
            raise ValueError("Object-progress sidecar LIBERO+ index SHA256 mismatch")
        if self.report["libero_plus_index_source_fingerprint"] != _require_sha256(
            source_fingerprint, "expected libero_plus_index_source_fingerprint"
        ):
            raise ValueError("Object-progress sidecar LIBERO+ index source fingerprint mismatch")
        if action_horizon != ACTION_HORIZON or self.report["action_horizon"] != action_horizon:
            raise ValueError(f"Object-progress action horizon must be exactly {ACTION_HORIZON}")

        frames_by_episode: dict[str, list[int]] = {}
        index_sample_ids: set[str] = set()
        for entry in entries:
            episode = f"{entry.suite}/{entry.task}/{entry.demo}"
            frame = int(entry.frame)
            sample_id = f"{episode}/{frame}"
            if sample_id in index_sample_ids:
                raise ValueError(f"LIBERO+ index contains duplicate sample ID {sample_id}")
            index_sample_ids.add(sample_id)
            frames_by_episode.setdefault(episode, []).append(frame)

        sidecar_frames: dict[str, list[int]] = {}
        episode_split_ids: dict[str, int] = {}
        split_ids = self._open_arrays()["split_ids"]
        for row, sample_id in enumerate(self.sample_ids):
            try:
                episode, frame_text = sample_id.rsplit("/", 1)
                frame = int(frame_text)
            except (ValueError, TypeError) as error:
                raise ValueError(f"Object-progress sidecar sample ID is malformed: {sample_id!r}") from error
            if frame < 0 or frame_text != str(frame) or sample_id not in index_sample_ids:
                raise ValueError(f"Object-progress sidecar sample is absent from LIBERO+ index: {sample_id}")
            split_id = int(split_ids[row])
            prior_split = episode_split_ids.setdefault(episode, split_id)
            if prior_split != split_id:
                raise ValueError(f"Object-progress episode spans multiple splits: {episode}")
            sidecar_frames.setdefault(episode, []).append(frame)

        for episode, actual in sidecar_frames.items():
            index_frames = frames_by_episode.get(episode)
            if index_frames is None:
                raise ValueError(f"Object-progress episode is absent from LIBERO+ index: {episode}")
            if index_frames != sorted(index_frames) or len(index_frames) != len(set(index_frames)):
                raise ValueError(f"LIBERO+ index frames are not unique and ordered for {episode}")
            expected = [frame for frame in index_frames if frame % self.query_stride == 0]
            if not expected or expected[0] != 0 or actual != expected:
                raise ValueError(
                    f"Object-progress episode {episode} must contain exactly frame 0,{self.query_stride},..."
                )

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_arrays"] = None
        return state

    def _open_arrays(self) -> dict[str, np.ndarray]:
        if self._arrays is not None:
            return self._arrays
        records = self.report.get("arrays")
        if not isinstance(records, dict) or set(records) != set(ARRAY_SPECS):
            raise ValueError("Object-progress sidecar report array schema mismatch")
        arrays: dict[str, np.ndarray] = {}
        rows = len(self.sample_ids)
        for name, (filename, dtype, row_shape) in ARRAY_SPECS.items():
            record = records.get(name)
            expected_shape = (rows, *row_shape)
            if not isinstance(record, dict):
                raise ValueError(f"Object-progress sidecar has no array record for {name}")
            if (
                record.get("filename") != filename
                or record.get("shape") != list(expected_shape)
                or record.get("dtype") != dtype.name
            ):
                raise ValueError(f"Object-progress sidecar {name} report contract mismatch")
            path = self.directory / filename
            if file_sha256(path) != _require_sha256(record.get("sha256"), f"arrays.{name}.sha256"):
                raise ValueError(f"Object-progress sidecar {name} hash mismatch")
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            if array.shape != expected_shape or array.dtype != dtype:
                raise ValueError(
                    f"Object-progress sidecar {name} contract mismatch: "
                    f"shape={array.shape}, dtype={array.dtype}; expected={expected_shape}, {dtype}"
                )
            arrays[name] = array

        for name in (
            "progress_phase_probabilities",
            "progress_role_probabilities",
            "progress_visual_slots",
            "progress_geometry",
        ):
            if not np.all(np.isfinite(arrays[name])):
                raise ValueError(f"Object-progress sidecar {name} contains non-finite values")
        probabilities = arrays["progress_role_probabilities"]
        if np.any(probabilities < 0) or np.any(probabilities > 1):
            raise ValueError("Object-progress sidecar role probabilities must be in [0,1]")
        if not np.allclose(np.sum(probabilities, axis=-1, dtype=np.float32), 1.0, atol=2e-3, rtol=0):
            raise ValueError("Object-progress sidecar role probabilities are not normalized")
        phase_probabilities = arrays["progress_phase_probabilities"]
        if np.any(phase_probabilities < 0) or np.any(phase_probabilities > 1):
            raise ValueError("Object-progress sidecar phase probabilities must be in [0,1]")
        if not np.allclose(np.sum(phase_probabilities, axis=-1, dtype=np.float32), 1.0, atol=2e-3, rtol=0):
            raise ValueError("Object-progress sidecar phase probabilities are not normalized")
        if not np.all(np.any(arrays["progress_slot_mask"], axis=1)):
            raise ValueError("Object-progress sidecar contains a row with no active slot")
        if np.any(arrays["split_ids"] > max(SPLIT_IDS.values())):
            raise ValueError("Object-progress sidecar contains an invalid split ID")
        self._arrays = arrays
        return arrays

    def has(self, sample_id: str, split: ObjectProgressSplit | None = None) -> bool:
        row = self.row_by_sample_id.get(sample_id)
        if row is None:
            return False
        if split is None:
            return True
        return int(self._open_arrays()["split_ids"][row]) == SPLIT_IDS[split]

    def lookup(self, sample_id: str) -> dict[str, np.ndarray]:
        try:
            row = self.row_by_sample_id[sample_id]
        except KeyError as error:
            raise KeyError(f"LIBERO+ sample has no object-progress sidecar row: {sample_id}") from error
        arrays = self._open_arrays()
        return {name: np.asarray(arrays[name][row]) for name in _OBSERVATION_FIELDS}
