import hashlib
import json

import pytest

from openpi.training.libero_plus import LiberoPlusIndex
from openpi.training.libero_plus import LiberoPlusIndexEntry
from scripts import audit_sif_training_capacity as audit

_SUITE = "fixture_suite"
_TASK = "fixture_task"
_TRAIN_DEMO = "demo_0"
_VALIDATION_DEMO = "demo_1"


def _canonical_fingerprint(payload):
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(serialized).hexdigest()


def _annotation(objects):
    return {name: [object_id, [0.1, 0.2, 0.3, 0.4]] for name, object_id in objects}


def _demo_metadata():
    return {
        "task_description": "fixture",
        "task_nouns": ["cup", "plate"],
        "exo_boxes": [
            _annotation([("cup", 1), ("cupboard", 2)]),
            _annotation([("cup", 1), ("bowl", 4)]),
        ],
        "ego_boxes": [
            _annotation([("plate", 3)]),
            _annotation([("plate", 3), ("spoon", 5)]),
        ],
    }


def _write_fixture(tmp_path):
    metainfo_path = tmp_path / "metainfo.json"
    metainfo_path.write_text(
        json.dumps({_TASK: {_TRAIN_DEMO: _demo_metadata(), _VALIDATION_DEMO: _demo_metadata()}}),
        encoding="utf-8",
    )
    entries = tuple(
        LiberoPlusIndexEntry(
            suite=_SUITE,
            task=_TASK,
            demo=demo,
            frame=frame,
            hdf5_path=str(tmp_path / "unused.hdf5"),
            metainfo_path=str(metainfo_path),
            num_frames=2,
        )
        for demo in (_TRAIN_DEMO, _VALIDATION_DEMO)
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

    evaluation_sample_ids = [f"{_SUITE}/{_TASK}/{_VALIDATION_DEMO}/0"]
    payload = {
        "version": 1,
        "seed": 42,
        "validation_fraction": 0.5,
        "index_source_fingerprint": index.source_fingerprint,
        "index_sha256": audit.file_sha256(index_path),
        "action_horizon": 1,
        "history_frames": 3,
        "max_objects": 32,
        "stride": 1,
        "evaluation_fingerprint": hashlib.sha256("\n".join(evaluation_sample_ids).encode()).hexdigest(),
        "train_demo_count": 1,
        "validation_demo_count": 1,
        "train_window_count": 2,
        "validation_window_count": 2,
        "evaluation_window_count": 1,
        "strata": [
            {
                "suite": _SUITE,
                "task": _TASK,
                "raw_demo_count": 2,
                "eligible_demo_count": 2,
                "short_demo_count": 0,
                "train_demos": [_TRAIN_DEMO],
                "validation_demos": [_VALIDATION_DEMO],
                "train_window_count": 2,
                "validation_window_count": 2,
                "evaluation_window_count": 1,
            }
        ],
        "evaluation_sample_ids": evaluation_sample_ids,
    }
    payload["manifest_fingerprint"] = _canonical_fingerprint(payload)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")), encoding="utf-8")
    return index_path, manifest_path, metainfo_path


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
    monkeypatch.setattr(audit, "EXPECTED_TRAIN_WINDOWS", 2)
    monkeypatch.setattr(audit, "EXPECTED_VALIDATION_WINDOWS", 2)
    monkeypatch.setattr(audit, "canonical_identity", lambda: expected_identity)
    monkeypatch.setattr(audit.evidence, "require_provenance_worktree", lambda _: provenance)
    return expected_identity, provenance


def test_complete_training_audit_is_deterministic_and_groups_all_train_windows(tmp_path):
    index_path, manifest_path, _ = _write_fixture(tmp_path)

    first = audit.audit_training_capacity(
        index_path, manifest_path, expected_train_windows=2, expected_validation_windows=2
    )
    second = audit.audit_training_capacity(
        index_path, manifest_path, expected_train_windows=2, expected_validation_windows=2
    )

    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
    assert first["schema"] == audit.AUDIT_SCHEMA
    assert first["identity"]["script_sha256"] == audit.file_sha256(audit._SCRIPT_PATH)  # noqa: SLF001
    assert (
        first["identity"]["ordered_train_sample_id_sha256"]
        == hashlib.sha256(f"{_SUITE}/{_TASK}/{_TRAIN_DEMO}/0\n{_SUITE}/{_TASK}/{_TRAIN_DEMO}/1".encode()).hexdigest()
    )
    assert first["hard_gates"]["train_window_count"] == 2
    assert first["hard_gates"]["validation_window_count"] == 2
    assert first["hard_gates"]["complete_demo_membership"] is True
    assert first["hard_gates"]["unique_index_sample_ids"] is True
    assert first["identity"]["metadata_source_fingerprint"]
    assert len(first["identity"]["metadata_file_sha256"]) == 1
    assert first["summary"]["by_suite"][_SUITE]["windows"] == 2
    assert first["summary"]["by_task"][f"{_SUITE}/{_TASK}"]["windows"] == 2

    perception = first["summary"]["global"]["raw_metadata_id_union_kperc16"]
    assert perception["count"] == 2
    assert perception["mean"] == 4.0
    assert perception["median"] == 4.0
    assert perception["max"] == 5
    assert perception["histogram"] == {"3": 1, "5": 1}
    assert perception["quantiles"] == {"p50": 3, "p90": 5, "p95": 5, "p99": 5}
    assert perception["max_witness_count"] == 1
    assert perception["max_witness_sample_ids"] == [f"{_SUITE}/{_TASK}/{_TRAIN_DEMO}/1"]
    assert perception["overflow_witness_sample_ids"] == []

    action = first["summary"]["global"]["raw_task_relevant_id_union_kact8"]
    assert action["histogram"] == {"2": 2}
    assert action["max"] == 2
    assert action["overflow"] == 0


def test_witness_examples_are_bounded_but_counts_remain_exact():
    distribution = audit._DistributionAccumulator(capacity=0)  # noqa: SLF001
    for index in range(audit.WITNESS_LIMIT + 5):
        distribution.add(1, f"sample-{index:02d}")

    summary = distribution.summary()
    assert summary["max_witness_count"] == audit.WITNESS_LIMIT + 5
    assert len(summary["max_witness_sample_ids"]) == audit.WITNESS_LIMIT
    assert summary["overflow"] == audit.WITNESS_LIMIT + 5
    assert len(summary["overflow_witness_sample_ids"]) == audit.WITNESS_LIMIT
    assert summary["max_witness_sample_ids"] == [f"sample-{index:02d}" for index in range(audit.WITNESS_LIMIT)]


def test_exact_task_noun_membership_does_not_match_substrings(tmp_path):
    index_path, manifest_path, metainfo_path = _write_fixture(tmp_path)
    metainfo = json.loads(metainfo_path.read_text())
    metainfo[_TASK][_TRAIN_DEMO]["task_nouns"] = ["cup"]
    metainfo_path.write_text(json.dumps(metainfo), encoding="utf-8")

    result = audit.audit_training_capacity(
        index_path, manifest_path, expected_train_windows=2, expected_validation_windows=2
    )

    action = result["summary"]["global"]["raw_task_relevant_id_union_kact8"]
    assert action["histogram"] == {"1": 2}


def test_task_nouns_and_annotation_length_are_exact_contracts(tmp_path):
    index_path, manifest_path, metainfo_path = _write_fixture(tmp_path)
    metainfo = json.loads(metainfo_path.read_text())
    metainfo[_TASK][_TRAIN_DEMO]["task_nouns"] = ["cup", "cup"]
    metainfo_path.write_text(json.dumps(metainfo), encoding="utf-8")

    with pytest.raises(ValueError, match="task_nouns contains duplicates"):
        audit.audit_training_capacity(
            index_path, manifest_path, expected_train_windows=2, expected_validation_windows=2
        )

    metainfo = json.loads(metainfo_path.read_text())
    metainfo[_TASK][_TRAIN_DEMO]["task_nouns"] = ["cup"]
    metainfo[_TASK][_TRAIN_DEMO]["exo_boxes"].append({})
    metainfo_path.write_text(json.dumps(metainfo), encoding="utf-8")

    with pytest.raises(ValueError, match="must contain exactly 2 frames"):
        audit.audit_training_capacity(
            index_path, manifest_path, expected_train_windows=2, expected_validation_windows=2
        )


def test_expected_canonical_identity_is_not_replaceable_by_self_consistent_inputs(tmp_path):
    index_path, manifest_path, _ = _write_fixture(tmp_path)
    expected = _fixture_identity(index_path, manifest_path)
    expected["manifest_sha256"] = "0" * 64

    with pytest.raises(ValueError, match=r"Canonical LIBERO\+ identity mismatch"):
        audit.audit_training_capacity(
            index_path,
            manifest_path,
            expected_train_windows=2,
            expected_validation_windows=2,
            expected_identity=expected,
        )


def test_duplicate_metadata_instance_id_is_a_hard_error(tmp_path):
    index_path, manifest_path, metainfo_path = _write_fixture(tmp_path)
    metainfo = json.loads(metainfo_path.read_text())
    metainfo[_TASK][_TRAIN_DEMO]["exo_boxes"][0]["duplicate"] = [1, [0.1, 0.2, 0.3, 0.4]]
    metainfo_path.write_text(json.dumps(metainfo), encoding="utf-8")

    with pytest.raises(ValueError, match="Ambiguous duplicate metadata object ID 1"):
        audit.audit_training_capacity(
            index_path, manifest_path, expected_train_windows=2, expected_validation_windows=2
        )


def test_manifest_demo_membership_must_cover_the_index_exactly(tmp_path):
    index_path, manifest_path, _ = _write_fixture(tmp_path)
    manifest = json.loads(manifest_path.read_text())
    manifest["strata"][0]["validation_demos"] = ["missing_demo"]
    manifest.pop("manifest_fingerprint")
    manifest["manifest_fingerprint"] = _canonical_fingerprint(manifest)
    manifest_path.write_text(json.dumps(manifest, sort_keys=True, separators=(",", ":")), encoding="utf-8")

    with pytest.raises(ValueError, match="absent from manifest membership"):
        audit.audit_training_capacity(
            index_path, manifest_path, expected_train_windows=2, expected_validation_windows=2
        )


def test_formal_write_is_external_exclusive_and_sidecar_detects_tamper(tmp_path, monkeypatch):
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


def test_formal_write_rejects_perception_overflow_before_creating_artifact(tmp_path, monkeypatch):
    index_path, manifest_path, metainfo_path = _write_fixture(tmp_path)
    metainfo = json.loads(metainfo_path.read_text())
    annotation = metainfo[_TASK][_TRAIN_DEMO]["exo_boxes"][0]
    annotation.update(_annotation([(f"extra_{object_id}", object_id) for object_id in range(10, 27)]))
    metainfo_path.write_text(json.dumps(metainfo), encoding="utf-8")
    _configure_formal_fixture(monkeypatch, index_path, manifest_path)
    output = tmp_path / "audit.json"

    with pytest.raises(ValueError, match="kperc16_overflow_windows"):
        audit.write_audit(index_path, manifest_path, output)
    assert not output.exists()


def test_formal_write_rejects_action_overflow_before_creating_artifact(tmp_path, monkeypatch):
    index_path, manifest_path, metainfo_path = _write_fixture(tmp_path)
    metainfo = json.loads(metainfo_path.read_text())
    task_names = [f"task_{index}" for index in range(9)]
    metainfo[_TASK][_TRAIN_DEMO]["task_nouns"] = task_names
    metainfo[_TASK][_TRAIN_DEMO]["exo_boxes"][0].update(
        _annotation([(name, object_id) for name, object_id in zip(task_names, range(10, 19), strict=True)])
    )
    metainfo_path.write_text(json.dumps(metainfo), encoding="utf-8")
    _configure_formal_fixture(monkeypatch, index_path, manifest_path)
    output = tmp_path / "audit.json"

    with pytest.raises(ValueError, match="kact8_overflow_windows"):
        audit.write_audit(index_path, manifest_path, output)
    assert not output.exists()


def test_formal_output_path_must_be_outside_repository():
    output = audit._REPO_ROOT / "forbidden-training-capacity-audit.json"  # noqa: SLF001

    with pytest.raises(ValueError, match="outside the repository"):
        audit._require_repo_external_output(output)  # noqa: SLF001
