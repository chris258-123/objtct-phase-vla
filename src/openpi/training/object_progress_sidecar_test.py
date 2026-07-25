import dataclasses
import json

import numpy as np
import pytest

from openpi.training.object_progress_sidecar import ARRAY_SPECS
from openpi.training.object_progress_sidecar import FLIP_CONTRACT
from openpi.training.object_progress_sidecar import OPENPI_VIEW_NAMES
from openpi.training.object_progress_sidecar import SOURCE_FINGERPRINT_KEYS
from openpi.training.object_progress_sidecar import SOURCE_VIEW_NAMES
from openpi.training.object_progress_sidecar import VIEW_MAPPING
from openpi.training.object_progress_sidecar import ObjectProgressSidecar
from openpi.training.object_progress_sidecar import file_sha256
from openpi.training.object_progress_sidecar import resolve_query_stride
from openpi.training.object_progress_sidecar import validate_human_finalization_report
from openpi.training.object_progress_sidecar import validate_orientation_source_report
from openpi.training.progress_sidecar import validate_annotation_approval_report


@dataclasses.dataclass(frozen=True)
class _Entry:
    suite: str
    task: str
    demo: str
    frame: int


def _write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")


def _write_human_report(path, *, complete=True):
    items = []
    for index in range(113):
        episode = f"libero_goal_oc/{index:04d}"
        output = path.parent / "annotations" / "libero_goal_oc" / f"episode_{index:04d}.json"
        _write_json(
            output,
            {
                "episode_id": index,
                "schema_version": "2.2",
                "provenance": {
                    "pipeline_version": "phase_manual_annotation_113_v1",
                    "vlm_model": "none_human_only",
                },
            },
        )
        items.append(
            {
                "episode": episode,
                "status": "completed",
                "output": str(output),
                "sha256": file_sha256(output),
            }
        )
    report = {
        "format": "phase_manual_annotation_finalization_report_v1",
        "total": 113,
        "counts": {
            "unstarted": 0 if complete else 1,
            "draft": 0,
            "completed": 113 if complete else 112,
            "excluded": 0,
        },
        "complete": complete,
        "items": items,
    }
    _write_json(path, report)
    return report


def _write_approval_report(path):
    source_root = path.parent / "source_annotations"
    source_report_path = source_root / "finalization_report.json"
    source_items = []
    approval_items = []
    provenance = {
        "pipeline_version": "phase_annotation_v2.8_strict_retry_reannotation_v1",
        "prompt_version": "provla_coarse_alignment_v1",
        "vlm_model": "doubao-seed-2-0-pro-260215",
    }
    for index in range(113):
        episode = f"libero_goal_oc/{index:04d}"
        source_output = source_root / "annotations" / "libero_goal_oc" / f"episode_{index:04d}.json"
        output = path.parent / "approved_annotations" / "libero_goal_oc" / f"episode_{index:04d}.json"
        source_payload = {"frame_labels": {"uncertainty_mask": [False]}, "provenance": provenance}
        output_payload = {"frame_labels": {"uncertainty_mask": [True]}, "provenance": provenance}
        _write_json(source_output, source_payload)
        _write_json(output, output_payload)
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
    _write_json(
        source_report_path,
        {
            "format": "phase_manual_annotation_finalization_report_v1",
            "total": 113,
            "complete": True,
            "items": source_items,
        },
    )
    _write_json(
        path,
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
        },
    )
    assert validate_annotation_approval_report(path) == file_sha256(path)
    return path


def _write_sidecar(path, *, rows=3):
    approval_report_path = path / "annotation_approval_report.json"
    _write_approval_report(approval_report_path)
    approval_sha256 = file_sha256(approval_report_path)
    query_report_path = path / "progress_query_index_report.json"
    manifest_sha256 = "a" * 64
    _write_json(
        query_report_path,
        {
            "status": "PASS",
            "format_version": "progress_query_index_v2",
            "manifest_sha256": manifest_sha256,
            "annotation_approval_report_sha256": approval_sha256,
            "future_frame_inputs": False,
        },
    )
    query_report_sha256 = file_sha256(query_report_path)

    arrays = {
        "progress_phase_probabilities": np.full((rows, 4), 0.25, dtype=np.float16),
        "progress_role_probabilities": np.zeros((rows, 3, 17), dtype=np.float16),
        "progress_visual_slots": np.ones((rows, 16, 2048), dtype=np.float16),
        "progress_geometry": np.ones((rows, 16, 8), dtype=np.float16),
        "progress_slot_mask": np.ones((rows, 16), dtype=np.bool_),
        "split_ids": np.zeros(rows, dtype=np.uint8),
    }
    arrays["progress_role_probabilities"][..., 0] = 1
    records = {}
    for name, (filename, _, _) in ARRAY_SPECS.items():
        np.save(path / filename, arrays[name], allow_pickle=False)
        records[name] = {
            "filename": filename,
            "sha256": file_sha256(path / filename),
            "shape": list(arrays[name].shape),
            "dtype": arrays[name].dtype.name,
        }
    sample_ids = [f"suite/task/demo_0/{5 * row}" for row in range(rows)]
    sample_path = path / "sample_ids.json"
    _write_json(sample_path, sample_ids)
    progress_config = {
        "model": {
            "feature_dim": 2048,
            "belief_dim": 256,
            "geometry_dim": 8,
            "history": 8,
            "max_slots": 16,
            "dropout": 0.1,
        },
        "epochs": 20,
        "query_stride": 5,
        "episodes_per_step": 4,
        "learning_rate": 3e-4,
        "weight_decay": 1e-4,
        "seed": 17,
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
    _write_json(path / "progress_config.json", progress_config)
    _write_json(path / "normalization.json", normalization)
    source_fingerprints = {
        name: (f"{index:x}"[-1] * 64) for index, name in enumerate(sorted(SOURCE_FINGERPRINT_KEYS), 1)
    }
    source_fingerprints["index_report"] = query_report_sha256
    report = {
        "status": "PASS",
        "schema": "object_progress_action_v3",
        "rows": rows,
        "manifest_sha256": manifest_sha256,
        "progress_checkpoint_sha256": "b" * 64,
        "normalization_sha256": file_sha256(path / "normalization.json"),
        "progress_config_sha256": file_sha256(path / "progress_config.json"),
        "annotation_approval_report_sha256": approval_sha256,
        "progress_query_index_report_sha256": query_report_sha256,
        "libero_plus_index_sha256": "e" * 64,
        "libero_plus_index_source_fingerprint": "f" * 64,
        "orientation": "training_horizontal_flip",
        "flip_contract": FLIP_CONTRACT,
        "source_views": list(SOURCE_VIEW_NAMES),
        "openpi_views": list(OPENPI_VIEW_NAMES),
        "view_mapping": VIEW_MAPPING,
        "query_stride": 5,
        "action_horizon": 10,
        "causal_episode_traversal": True,
        "future_frame_inputs": False,
        "source_fingerprints": source_fingerprints,
        "checkpoint_source_fingerprints": source_fingerprints,
        "sample_ids": {"filename": sample_path.name, "rows": rows, "sha256": file_sha256(sample_path)},
        "arrays": records,
    }
    _write_json(path / "report.json", report)
    return arrays, report, approval_report_path, query_report_path


def _load(path, approval_report_path, query_report_path):
    return ObjectProgressSidecar(
        path,
        annotation_approval_report=approval_report_path,
        progress_query_index_report=query_report_path,
    )


def test_sidecar_authenticates_and_returns_observation_fields(tmp_path):
    _, _, approval_report, query_report = _write_sidecar(tmp_path)
    sidecar = _load(tmp_path, approval_report, query_report)
    sidecar.validate_libero_plus_index(
        [_Entry("suite", "task", "demo_0", frame) for frame in range(11)],
        index_sha256="e" * 64,
        source_fingerprint="f" * 64,
        action_horizon=10,
    )
    assert sidecar.has("suite/task/demo_0/0", "train")
    observation = sidecar.lookup("suite/task/demo_0/10")
    assert set(observation) == {
        "progress_phase_probabilities",
        "progress_role_probabilities",
        "progress_visual_slots",
        "progress_geometry",
        "progress_slot_mask",
    }


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda report: report.update(schema="old_schema"), "Unsupported"),
        (lambda report: report.update(annotation_approval_report_sha256="bad"), "SHA256"),
        (lambda report: report.update(future_frame_inputs=True), "future-frame"),
        (lambda report: report.update(causal_episode_traversal=False), "causal"),
        (lambda report: report.update(flip_contract={"applied": False}), "flip contract"),
        (lambda report: report.update(action_horizon=9), "action_horizon"),
        (lambda report: report.update(checkpoint_source_fingerprints={}), "source fingerprints"),
    ],
)
def test_sidecar_fails_closed_on_release_contract_mutation(tmp_path, mutation, message):
    _, report, approval_report, query_report = _write_sidecar(tmp_path)
    mutation(report)
    _write_json(tmp_path / "report.json", report)
    with pytest.raises(ValueError, match=message):
        _load(tmp_path, approval_report, query_report)


def test_sidecar_rejects_v1_schema(tmp_path):
    _, report, approval_report, query_report = _write_sidecar(tmp_path)
    report["schema"] = "object_progress_action_v1"
    _write_json(tmp_path / "report.json", report)
    with pytest.raises(ValueError, match="Unsupported"):
        _load(tmp_path, approval_report, query_report)


def test_human_report_requires_complete_113_and_authenticates_each_output(tmp_path):
    report_path = tmp_path / "finalization_report.json"
    report = _write_human_report(report_path, complete=False)
    with pytest.raises(ValueError, match="complete"):
        validate_human_finalization_report(report_path)
    report["complete"] = True
    report["counts"] = {"unstarted": 0, "draft": 0, "completed": 113, "excluded": 0}
    report["items"][0]["sha256"] = "0" * 64
    _write_json(report_path, report)
    with pytest.raises(ValueError, match="hash mismatch"):
        validate_human_finalization_report(report_path)


def test_query_stride_override_must_equal_checkpoint_stride():
    assert resolve_query_stride(5, None) == 5
    assert resolve_query_stride(5, 5) == 5
    with pytest.raises(ValueError, match="must equal"):
        resolve_query_stride(5, 4)


def test_orientation_source_report_fails_closed(tmp_path):
    report_path = tmp_path / "visual_summary.json"
    _write_json(
        report_path,
        {
            "status": "PASS",
            "orientation": "training_horizontal_flip",
            "flip_contract": FLIP_CONTRACT,
            "source_views": list(SOURCE_VIEW_NAMES),
            "openpi_views": list(OPENPI_VIEW_NAMES),
            "view_mapping": VIEW_MAPPING,
            "future_frame_inputs": False,
        },
    )
    assert validate_orientation_source_report(report_path, "visual") == file_sha256(report_path)
    payload = json.loads(report_path.read_text())
    payload["future_frame_inputs"] = True
    _write_json(report_path, payload)
    with pytest.raises(ValueError, match="causal flip contract"):
        validate_orientation_source_report(report_path, "visual")


def test_sidecar_rejects_progress_config_and_normalization_tampering(tmp_path):
    _, report, approval_report, query_report = _write_sidecar(tmp_path)
    config_path = tmp_path / "progress_config.json"
    config = json.loads(config_path.read_text())
    config["query_stride"] = 4
    _write_json(config_path, config)
    report["progress_config_sha256"] = file_sha256(config_path)
    _write_json(tmp_path / "report.json", report)
    with pytest.raises(ValueError, match="progress_config"):
        _load(tmp_path, approval_report, query_report)

    _, report, approval_report, query_report = _write_sidecar(tmp_path)
    normalization_path = tmp_path / "normalization.json"
    normalization = json.loads(normalization_path.read_text())
    normalization["action_std"][0] = 0
    _write_json(normalization_path, normalization)
    report["normalization_sha256"] = file_sha256(normalization_path)
    _write_json(tmp_path / "report.json", report)
    with pytest.raises(ValueError, match="positive"):
        _load(tmp_path, approval_report, query_report)


def test_sidecar_rejects_mixed_episode_split_and_incomplete_index_cadence(tmp_path):
    arrays, report, approval_report, query_report = _write_sidecar(tmp_path)
    arrays["split_ids"][1] = 1
    split_path = tmp_path / ARRAY_SPECS["split_ids"][0]
    np.save(split_path, arrays["split_ids"], allow_pickle=False)
    report["arrays"]["split_ids"]["sha256"] = file_sha256(split_path)
    _write_json(tmp_path / "report.json", report)
    with pytest.raises(ValueError, match="multiple splits"):
        _load(tmp_path, approval_report, query_report)

    _, _, approval_report, query_report = _write_sidecar(tmp_path)
    sidecar = _load(tmp_path, approval_report, query_report)
    with pytest.raises(ValueError, match="exactly frame"):
        sidecar.validate_libero_plus_index(
            [_Entry("suite", "task", "demo_0", frame) for frame in range(16)],
            index_sha256="e" * 64,
            source_fingerprint="f" * 64,
            action_horizon=10,
        )


def test_sidecar_rejects_semantically_invalid_arrays_with_authenticated_hashes(tmp_path):
    arrays, report, approval_report, query_report = _write_sidecar(tmp_path)
    arrays["progress_role_probabilities"][0] = 0
    path = tmp_path / ARRAY_SPECS["progress_role_probabilities"][0]
    np.save(path, arrays["progress_role_probabilities"], allow_pickle=False)
    report["arrays"]["progress_role_probabilities"]["sha256"] = file_sha256(path)
    _write_json(tmp_path / "report.json", report)
    with pytest.raises(ValueError, match="not normalized"):
        _load(tmp_path, approval_report, query_report)
