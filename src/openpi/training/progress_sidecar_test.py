import json

import numpy as np
import pytest

from openpi.training.object_progress_sidecar import validate_human_finalization_report
from openpi.training.progress_sidecar import ARRAY_SPECS
from openpi.training.progress_sidecar import EXPECTED_ELIGIBLE_EPISODES
from openpi.training.progress_sidecar import FORMAT_VERSION
from openpi.training.progress_sidecar import ProgressSidecar
from openpi.training.progress_sidecar import file_sha256
from openpi.training.progress_sidecar import load_approved_progress_manifest
from openpi.training.progress_sidecar import load_human_final_manifest
from openpi.training.progress_sidecar import progress_transition_mask
from openpi.training.progress_sidecar import resolve_role_address
from openpi.training.progress_sidecar import schema_sha256
from openpi.training.progress_sidecar import validate_annotation_approval_report


def _write_sidecar(path):
    rows = EXPECTED_ELIGIBLE_EPISODES
    arrays = {
        "episode_indices": np.arange(rows, dtype=np.int32),
        "frame_indices": np.zeros(rows, dtype=np.int32),
        "primitive_ids": np.zeros(rows, dtype=np.uint8),
        "skill_ids": np.zeros(rows, dtype=np.uint8),
        "phase_ids": np.zeros(rows, dtype=np.uint8),
        "transition": np.zeros(rows, dtype=np.bool_),
        "completion": np.zeros(rows, dtype=np.bool_),
        "role_object_ids": np.full((rows, 3), -1, dtype=np.int32),
        "role_valid": np.zeros((rows, 3), dtype=np.bool_),
        "uncertainty": np.zeros(rows, dtype=np.bool_),
    }
    sample_path = path / "sample_ids.txt"
    sample_path.write_text("".join(f"suite/task/demo_{row}/0\n" for row in range(rows)))
    files = {"sample_ids.txt": {"rows": rows, "sha256": file_sha256(sample_path)}}
    for name, (filename, dtype, tail_shape) in ARRAY_SPECS.items():
        assert arrays[name].shape == (rows, *tail_shape)
        assert arrays[name].dtype == dtype
        array_path = path / filename
        np.save(array_path, arrays[name], allow_pickle=False)
        files[filename] = {
            "dtype": dtype.name,
            "sha256": file_sha256(array_path),
            "shape": list(arrays[name].shape),
        }
    report = {
        "status": "PASS",
        "format_version": FORMAT_VERSION,
        "schema_sha256": schema_sha256(),
        "eligible_episodes": rows,
        "annotation_approval_report_sha256": "a" * 64,
        "action_horizon": 10,
        "rows": rows,
        "files": files,
    }
    (path / "report.json").write_text(json.dumps(report))


def _aliases(task, role, source, *, candidate, selector):
    return {
        "format_version": "progress_role_aliases_v1",
        "tasks": {task: {role: {source: {"candidate": candidate, "selector": selector}}}},
    }


def test_progress_sidecar_loads_strict_sample_identity(tmp_path):
    _write_sidecar(tmp_path)
    sidecar = ProgressSidecar(tmp_path)
    sample_id = "suite/task/demo_17/0"
    assert sidecar.has(sample_id)
    assert sidecar.lookup(sample_id)["progress_role_object_ids"].tolist() == [-1, -1, -1]
    with pytest.raises(KeyError, match="no progress sidecar row"):
        sidecar.lookup("suite/task/missing/0")


def test_new_build_path_rejects_old_self_authorized_manifest(tmp_path):
    manifest_path = tmp_path / "automated_1443.json"
    manifest_path.write_text(
        json.dumps(
            {
                "total": 1443,
                "training_eligible": 1443,
                "excluded": 0,
                "unresolved_review": 0,
                "episodes": [],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="human_final_progress_manifest_v1"):
        load_human_final_manifest(manifest_path)


def test_human_only_validator_remains_separate_from_agent_approval(tmp_path):
    report_path = tmp_path / "agent_approval.json"
    report_path.write_text(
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
                "source_finalization_report": "missing.json",
                "source_finalization_report_sha256": "0" * 64,
                "normalization": {
                    "method": "segment_start_boundary_radius_v1",
                    "field": "frame_labels.uncertainty_mask",
                    "source_provenance_preserved": True,
                },
                "items": [],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="source finalization"):
        validate_annotation_approval_report(report_path)
    with pytest.raises(ValueError, match="human_final_progress_manifest_v1"):
        load_human_final_manifest(report_path)
    with pytest.raises(ValueError, match="Human finalization report format"):
        validate_human_finalization_report(report_path)


def test_approved_manifest_loader_requires_v2_format(tmp_path):
    manifest_path = tmp_path / "approved.json"
    manifest_path.write_text(json.dumps({"format_version": "human_final_progress_manifest_v1"}), encoding="utf-8")
    with pytest.raises(ValueError, match="approved_progress_manifest_v2"):
        load_approved_progress_manifest(manifest_path)


def test_progress_sidecar_rejects_file_tamper(tmp_path):
    _write_sidecar(tmp_path)
    path = tmp_path / ARRAY_SPECS["phase_ids"][0]
    phase = np.load(path)
    phase[0] = 1
    np.save(path, phase, allow_pickle=False)
    with pytest.raises(ValueError, match="file record mismatch"):
        ProgressSidecar(tmp_path)


def test_progress_sidecar_rejects_invalid_role_sentinel(tmp_path):
    _write_sidecar(tmp_path)
    path = tmp_path / ARRAY_SPECS["role_object_ids"][0]
    role_ids = np.load(path)
    role_ids[0, 0] = 0
    np.save(path, role_ids, allow_pickle=False)
    report_path = tmp_path / "report.json"
    report = json.loads(report_path.read_text())
    report["files"][path.name]["sha256"] = file_sha256(path)
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Invalid progress roles"):
        ProgressSidecar(tmp_path)


def test_progress_sidecar_rejects_phase_primitive_disagreement(tmp_path):
    _write_sidecar(tmp_path)
    path = tmp_path / ARRAY_SPECS["phase_ids"][0]
    phase = np.load(path)
    phase[0] = 1
    np.save(path, phase, allow_pickle=False)
    report_path = tmp_path / "report.json"
    report = json.loads(report_path.read_text())
    report["files"][path.name]["sha256"] = file_sha256(path)
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="primitive taxonomy"):
        ProgressSidecar(tmp_path)


def test_address_resolution_requires_task_scoped_alias():
    boxes = {
        "moka pot 1": [1, [0.8, 0.5, 0.1, 0.1]],
        "moka pot 2": [2, [0.2, 0.5, 0.1, 0.1]],
    }
    aliases = _aliases("task8", "primary", "left moka pot", candidate="moka pot", selector="leftmost")
    used = set()
    slot, resolved, selector = resolve_role_address(
        task="task8",
        role="primary",
        source="left moka pot",
        candidates=sorted(boxes),
        task_nouns=["moka pot 1", "moka pot 2"],
        initial_boxes=boxes,
        aliases=aliases,
        used_aliases=used,
    )
    assert (slot, resolved, selector) == (2, "moka pot 2", "leftmost")
    assert used == {("task8", "primary", "left moka pot")}
    with pytest.raises(ValueError, match="No exact address mapping"):
        resolve_role_address(
            task="different_task",
            role="primary",
            source="left moka pot",
            candidates=sorted(boxes),
            task_nouns=["moka pot 1", "moka pot 2"],
            initial_boxes=boxes,
            aliases=aliases,
            used_aliases=set(),
        )


def test_address_resolution_rejects_ambiguous_exact_match():
    boxes = {
        "plate 1": [1, [0.2, 0.5, 0.1, 0.1]],
        "plate 2": [2, [0.8, 0.5, 0.1, 0.1]],
    }
    with pytest.raises(ValueError, match="Ambiguous exact address mapping"):
        resolve_role_address(
            task="two_plates",
            role="goal",
            source="plate",
            candidates=sorted(boxes),
            task_nouns=["plate 1", "plate 2"],
            initial_boxes=boxes,
            aliases={"format_version": "progress_role_aliases_v1", "tasks": {}},
            used_aliases=set(),
        )


def test_progress_transition_marks_primitive_and_role_events():
    episode = np.asarray([0, 0, 0, 0, 1], dtype=np.int32)
    primitive = np.asarray([0, 0, 1, 1, 2], dtype=np.uint8)
    skill = np.asarray([0, 0, 0, 0, 1], dtype=np.uint8)
    role_ids = np.asarray([[10, -1, -1], [10, -1, -1], [10, -1, -1], [20, -1, -1], [30, -1, -1]])
    role_valid = role_ids > 0
    assert progress_transition_mask(episode, primitive, skill, role_ids, role_valid).tolist() == [
        False,
        False,
        True,
        True,
        False,
    ]
