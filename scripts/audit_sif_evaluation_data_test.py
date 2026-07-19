import hashlib
import json

import h5py
import numpy as np
import pytest
import torch

from openpi.training.libero_plus import LiberoPlusIndex
from openpi.training.libero_plus import LiberoPlusIndexEntry
from scripts import audit_sif_evaluation_data as audit

_SUITE = "fixture_suite"
_TASK = "fixture_task"
_DEMO = "demo_0"


def _canonical_fingerprint(payload):
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(serialized).hexdigest()


def _tight_boxes_for_frame(frame, view):
    if frame == 0 and view == "exo":
        return {
            1: [0.0, 0.0, 3 / 8, 2 / 8],
            2: [3 / 8, 2 / 8, 4 / 8, 3 / 8],
            3: [0.0, 5 / 8, 2 / 8, 3 / 8],
        }
    if frame == 0 and view == "ego":
        return {1: [6 / 8, 6 / 8, 2 / 8, 2 / 8]}
    if frame == 1 and view == "exo":
        return {1: [1 / 8, 1 / 8, 2 / 8, 2 / 8], 17: [4 / 8, 2 / 8, 2 / 8, 3 / 8], 24: [6 / 8, 5 / 8, 2 / 8, 3 / 8]}
    return {2: [2 / 8, 4 / 8, 3 / 8, 2 / 8], 24: [6 / 8, 0.0, 2 / 8, 2 / 8]}


def _annotation(count, frame, view):
    annotation = {f"object_{object_id:02d}": [object_id, [0.1, 0.1, 0.1, 0.1]] for object_id in range(1, count + 1)}
    tight = _tight_boxes_for_frame(frame, view)
    for object_id, box in tight.items():
        annotation[f"object_{object_id:02d}"][1] = box
    if frame == 0 and view == "exo":
        x, y, width, height = tight[2]
        annotation["object_02"][1] = [x + width / 2, y + height / 2, width, height]
        x, y, width, height = tight[3]
        annotation["object_03"][1] = [y, x, height, width]
    return annotation


def _segmentation(frame, view):
    segmentation = np.zeros((8, 8), dtype=np.int32)
    if frame == 0 and view == "exo":
        segmentation[0:2, 0:3] = 1
        segmentation[2:5, 3:7] = 2
        segmentation[5:8, 0:2] = 3
        segmentation[7, 7] = 99
    elif frame == 0:
        segmentation[6:8, 6:8] = 1
        segmentation[0, 0] = 98
    elif view == "exo":
        segmentation[1:3, 1:3] = 1
        segmentation[2:5, 4:6] = 17
        segmentation[5:8, 6:8] = 24
        segmentation[0, 7] = 100
    else:
        segmentation[4:6, 2:5] = 2
        segmentation[0:2, 6:8] = 24
    return segmentation


def _write_fixture(tmp_path):
    metainfo_path = tmp_path / "metainfo.json"
    metainfo = {
        _TASK: {
            _DEMO: {
                "task_description": "fixture",
                "task_nouns": ["object_01", "object_02", "object_24"],
                "exo_boxes": [_annotation(17, 0, "exo"), _annotation(24, 1, "exo")],
                "ego_boxes": [_annotation(17, 0, "ego"), _annotation(24, 1, "ego")],
            }
        }
    }
    metainfo_path.write_text(json.dumps(metainfo), encoding="utf-8")

    hdf5_path = tmp_path / "fixture.hdf5"
    with h5py.File(hdf5_path, "w") as shard:
        demo = shard.create_group(f"data/{_DEMO}")
        obs = demo.create_group("obs")
        obs.create_dataset(
            "agentview_seg",
            data=np.stack([_segmentation(frame, "exo") for frame in range(2)]),
        )
        obs.create_dataset(
            "eye_in_hand_seg",
            data=np.stack([_segmentation(frame, "ego") for frame in range(2)]),
        )
        demo.create_dataset("actions", data=np.zeros((2, 7), dtype=np.float32))

    entries = tuple(
        LiberoPlusIndexEntry(
            suite=_SUITE,
            task=_TASK,
            demo=_DEMO,
            frame=frame,
            hdf5_path=str(hdf5_path),
            metainfo_path=str(metainfo_path),
            num_frames=2,
        )
        for frame in range(2)
    )
    index = LiberoPlusIndex(
        entries=entries,
        root=str(tmp_path),
        action_horizon=1,
        history_frames=3,
        max_objects=32,
        stride=1,
        source_fingerprint="fixture-source-fingerprint",
    )
    index_path = tmp_path / "index.json"
    index.save(index_path)

    sample_ids = [f"{_SUITE}/{_TASK}/{_DEMO}/{frame}" for frame in range(2)]
    payload = {
        "version": 1,
        "seed": 42,
        "index_source_fingerprint": index.source_fingerprint,
        "index_sha256": audit.file_sha256(index_path),
        "action_horizon": 1,
        "history_frames": 3,
        "max_objects": 32,
        "stride": 1,
        "evaluation_fingerprint": audit.ordered_sample_id_sha256(sample_ids),
        "train_demo_count": 0,
        "validation_demo_count": 1,
        "train_window_count": 0,
        "validation_window_count": 2,
        "evaluation_window_count": 2,
        "strata": [],
        "evaluation_sample_ids": sample_ids,
    }
    payload["manifest_fingerprint"] = _canonical_fingerprint(payload)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")), encoding="utf-8")
    return index_path, manifest_path, metainfo_path


def _pair(result, object_id, convention):
    return next(
        pair
        for pair in result["records"]["box_pairs"]
        if pair["source_frame"] == 0 and pair["view"] == "exo" and pair["object_id"] == object_id
    )["errors"]["tight_to_metadata"][convention]


def _fixture_identity(index_path, manifest_path):
    index = LiberoPlusIndex.load(index_path)
    manifest = json.loads(manifest_path.read_text())
    return {
        "index_sha256": audit.file_sha256(index_path),
        "index_source_fingerprint": index.source_fingerprint,
        "manifest_sha256": audit.file_sha256(manifest_path),
        "manifest_fingerprint": manifest["manifest_fingerprint"],
        "evaluation_fingerprint": manifest["evaluation_fingerprint"],
    }


def _configure_formal_fixture(monkeypatch, index_path, manifest_path):
    expected_identity = _fixture_identity(index_path, manifest_path)
    provenance = (["uv.lock"], {"uv.lock": "fixture-sha256"})
    monkeypatch.setattr(audit, "EXPECTED_WINDOWS", 2)
    monkeypatch.setattr(audit, "canonical_identity", lambda: expected_identity)
    monkeypatch.setattr(audit.evidence, "require_provenance_worktree", lambda _: provenance)
    return expected_identity, provenance


def test_complete_fixture_audit_binds_geometry_capacity_groups_and_fingerprints(tmp_path):
    index_path, manifest_path, _ = _write_fixture(tmp_path)

    first = audit.audit_evaluation_data(index_path, manifest_path, expected_windows=2)
    second = audit.audit_evaluation_data(index_path, manifest_path, expected_windows=2)

    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
    assert first["schema"] == audit.AUDIT_SCHEMA
    assert first["identity"]["index_sha256"] == audit.file_sha256(index_path)
    assert first["identity"]["manifest_sha256"] == audit.file_sha256(manifest_path)
    assert first["identity"]["script_sha256"] == audit.file_sha256(audit._SCRIPT_PATH)  # noqa: SLF001
    assert first["identity"]["ordered_sample_id_sha256"] == first["identity"]["evaluation_fingerprint"]
    assert first["hard_gates"]["frame_view_count"] == 12
    assert first["hard_gates"]["field_background_mass_positive"] is True
    assert first["hard_gates"]["field_foreground_mass_positive"] is True

    windows = first["records"]["windows"]
    assert windows[0]["history_indices"] == [0, 0, 0]
    assert windows[1]["history_indices"] == [0, 0, 1]
    assert windows[0]["raw_annotation_union_count"] == 17
    assert windows[0]["raw_annotation_candidate_k"] == 24
    assert windows[1]["raw_annotation_union_count"] == 24
    assert windows[1]["raw_annotation_candidate_k"] == 24
    raw_capacity = first["summary"]["global"]["capacity"]["window_raw_annotation_union"]
    assert raw_capacity["thresholds"]["16"] == {"covered": 0, "overflow": 2, "exact": 0, "coverage": 0.0}
    assert raw_capacity["thresholds"]["24"]["covered"] == 2
    assert raw_capacity["selected_candidate_k"] == {"16": 0, "24": 2, "32": 0, "none": 0}
    assert raw_capacity["selected_k"] == 24
    assert first["summary"]["global"]["selected_perception_k"] == 24
    action_capacity = first["summary"]["global"]["capacity"]["window_raw_task_relevant_union_kact8"]
    assert action_capacity["capacity"] == 8
    assert action_capacity["coverage"] == 1.0
    assert windows[1]["raw_task_relevant_union_ids"] == [1, 2, 24]

    assert np.allclose(_pair(first, 1, "xywh"), 0.0)
    assert np.allclose(_pair(first, 2, "center_xywh_to_top_left"), 0.0)
    assert np.allclose(_pair(first, 3, "yxhw"), 0.0)
    assert first["summary"]["global"]["windows"] == 2
    assert first["summary"]["by_suite"][_SUITE]["windows"] == 2
    assert first["summary"]["by_task"][f"{_SUITE}/{_TASK}"]["windows"] == 2
    assert first["summary"]["global"]["valid_same_id_box_mask_pairs"] > 0
    assert first["summary"]["global"]["metadata_without_mask"] > 0
    assert first["summary"]["global"]["segmentation_orphans"] > 0
    assert any(record["object_id"] == 99 for record in first["records"]["unmatched"]["segmentation_orphans"])
    field_summary = first["summary"]["global"]["field_statistics"]
    assert field_summary["partition_max_error"]["max"] <= 1e-10
    assert np.isclose(
        field_summary["background_mass_fraction"]["mean"] + field_summary["foreground_mass_fraction"]["mean"],
        1.0,
    )
    geometry = first["summary"]["global"]["geometry"]
    assert geometry["soft_boundary_to_metadata_xywh"]["p95_per_box"] is not None
    assert geometry["soft_boundary_to_metadata_xywh_aligned_giou"]["count"] > 0
    assert set(geometry["coco_256_area_buckets"]) == {"small", "medium", "large"}


def test_partition_and_soft_boundary_operator_are_finite_differentiable_and_monotonic():
    segmentation = np.zeros((8, 8), dtype=np.int32)
    segmentation[1:4, 2:6] = 3
    segmentation[5:7, 6:8] = 1
    partition, object_ids = audit.resize_instance_partition(segmentation, [3, 1])
    assert object_ids == (1, 3)
    assert torch.allclose(torch.sum(partition, dim=0), torch.ones((16, 16), dtype=torch.float64))

    logits = torch.zeros((16, 16), dtype=torch.float64, requires_grad=True)
    box = audit.soft_boundary_box(torch.sigmoid(logits))
    target = torch.tensor([0.13, 0.29, 0.41, 0.22], dtype=torch.float64)
    weights = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64)
    loss = torch.sum(weights * torch.square(box - target))
    loss.backward()
    assert torch.isfinite(box).all()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert torch.count_nonzero(logits.grad) > 0.9 * logits.numel()

    base = torch.zeros((16, 16), dtype=torch.float64)
    base[4:8, 3:7] = 1.0
    shifted = torch.zeros_like(base)
    shifted[4:8, 6:10] = 1.0
    larger = torch.zeros_like(base)
    larger[3:10, 2:10] = 1.0
    base_box = audit.soft_boundary_box(base)
    shifted_box = audit.soft_boundary_box(shifted)
    larger_box = audit.soft_boundary_box(larger)
    assert torch.allclose(base_box, torch.tensor([3 / 16, 4 / 16, 4 / 16, 4 / 16], dtype=torch.float64))
    assert torch.allclose(shifted_box, torch.tensor([6 / 16, 4 / 16, 4 / 16, 4 / 16], dtype=torch.float64))
    assert torch.allclose(larger_box, torch.tensor([2 / 16, 3 / 16, 8 / 16, 7 / 16], dtype=torch.float64))
    assert shifted_box[0] > base_box[0]
    assert torch.allclose(shifted_box[1:], base_box[1:])
    assert larger_box[2] > base_box[2]
    assert larger_box[3] > base_box[3]

    nonconvex = torch.zeros_like(base)
    nonconvex[2:9, 4] = 1.0
    nonconvex[8, 4:12] = 1.0
    assert torch.allclose(
        audit.soft_boundary_box(nonconvex),
        torch.tensor([4 / 16, 2 / 16, 8 / 16, 7 / 16], dtype=torch.float64),
    )


def test_duplicate_metadata_instance_id_is_a_hard_error(tmp_path):
    index_path, manifest_path, metainfo_path = _write_fixture(tmp_path)
    metainfo = json.loads(metainfo_path.read_text())
    metainfo[_TASK][_DEMO]["exo_boxes"][0]["duplicate"] = [1, [0.0, 0.0, 0.1, 0.1]]
    metainfo_path.write_text(json.dumps(metainfo), encoding="utf-8")

    with pytest.raises(ValueError, match="Ambiguous duplicate metadata object ID 1"):
        audit.audit_evaluation_data(index_path, manifest_path, expected_windows=2)


def test_no_candidate_perception_capacity_is_a_hard_error(tmp_path):
    index_path, manifest_path, metainfo_path = _write_fixture(tmp_path)
    metainfo = json.loads(metainfo_path.read_text())
    for view in ("exo_boxes", "ego_boxes"):
        for object_id in range(25, 34):
            metainfo[_TASK][_DEMO][view][1][f"object_{object_id:02d}"] = [
                object_id,
                [0.1, 0.1, 0.1, 0.1],
            ]
    metainfo_path.write_text(json.dumps(metainfo), encoding="utf-8")

    with pytest.raises(ValueError, match="No candidate perception capacity"):
        audit.audit_evaluation_data(index_path, manifest_path, expected_windows=2)


def test_expected_canonical_identity_is_not_replaceable_by_self_consistent_inputs(tmp_path):
    index_path, manifest_path, _ = _write_fixture(tmp_path)
    expected = _fixture_identity(index_path, manifest_path)
    expected["manifest_sha256"] = "0" * 64

    with pytest.raises(ValueError, match=r"Canonical LIBERO\+ identity mismatch"):
        audit.audit_evaluation_data(
            index_path,
            manifest_path,
            expected_windows=2,
            expected_identity=expected,
        )


@pytest.mark.parametrize("field", ["index_sha256", "evaluation_fingerprint"])
def test_input_fingerprint_tamper_is_rejected(tmp_path, field):
    index_path, manifest_path, _ = _write_fixture(tmp_path)
    manifest = json.loads(manifest_path.read_text())
    manifest[field] = "0" * 64
    manifest.pop("manifest_fingerprint")
    manifest["manifest_fingerprint"] = _canonical_fingerprint(manifest)
    manifest_path.write_text(json.dumps(manifest, sort_keys=True, separators=(",", ":")), encoding="utf-8")

    with pytest.raises(ValueError, match="SHA256 mismatch|sample-ID digest"):
        audit.audit_evaluation_data(index_path, manifest_path, expected_windows=2)


def test_exclusive_output_sidecar_detects_output_tamper(tmp_path, monkeypatch):
    index_path, manifest_path, _ = _write_fixture(tmp_path)
    output = tmp_path / "audit.json"
    expected_identity, provenance = _configure_formal_fixture(monkeypatch, index_path, manifest_path)

    result, sidecar = audit.write_audit(index_path, manifest_path, output)

    assert json.loads(output.read_text()) == result
    assert result["identity"]["canonical"] == {
        "expected": expected_identity,
        "observed": expected_identity,
        "verified": True,
    }
    assert result["identity"]["worktree_provenance"] == {
        "dirty_files": provenance[0],
        "dirty_file_sha256": provenance[1],
    }
    assert audit.verify_audit_sidecar(output) == sidecar
    with pytest.raises(FileExistsError, match="Refusing to replace"):
        audit.write_audit(index_path, manifest_path, output)

    output.write_bytes(output.read_bytes() + b" ")
    with pytest.raises(ValueError, match="sidecar mismatch"):
        audit.verify_audit_sidecar(output)


def test_formal_write_rejects_task_relevant_action_slot_overflow(tmp_path, monkeypatch):
    index_path, manifest_path, metainfo_path = _write_fixture(tmp_path)
    metainfo = json.loads(metainfo_path.read_text())
    metainfo[_TASK][_DEMO]["task_nouns"] = [f"object_{object_id:02d}" for object_id in range(1, 10)]
    metainfo_path.write_text(json.dumps(metainfo), encoding="utf-8")
    _configure_formal_fixture(monkeypatch, index_path, manifest_path)
    output = tmp_path / "audit.json"

    with pytest.raises(ValueError, match="Kact=8 overflow"):
        audit.write_audit(index_path, manifest_path, output)
    assert not output.exists()
