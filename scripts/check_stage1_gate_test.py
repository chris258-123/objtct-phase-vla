import hashlib
import json

import numpy as np
import pytest

from openpi.training import evidence as _evidence
from scripts import check_stage1_gate


def _fingerprint(digit: str):
    return {
        "schema": _evidence.TRAINABLE_PARAMS_SCHEMA,
        "version": 1,
        "algorithm": "sha256",
        "scope": "trainable",
        "sha256": digit * 64,
        "leaf_count": 2,
        "element_count": 4,
        "byte_count": 16,
    }


def _rms(values):
    return {"batches": values, "mean": float(np.mean(values)), "max": max(values)}


def _evaluation(state_step: int, fingerprint, *, strict_boundaries: bool = False):
    component_losses = {
        "box_l1": 0.9,
        "box_giou": 0.9,
        "objectness": 0.9,
        "mask_bce": 0.9,
        "mask_dice": 0.9,
        "tracking": 1.1,
        "relevance": 1.1,
    }
    metrics = {
        "mean_giou": 0.0,
        "box_l1": 0.35,
        "mask_dice": 0.15,
        "objectness_f1": 0.40,
        "top8_relevance_recall": 0.75,
        "temporal_retrieval": 0.10,
        "temporal_retrieval_chance": 0.0,
        "id_switch_rate": 0.5,
    }
    structural_loss = 8.22
    structured_rms = [1.0] * 64
    if state_step == 0:
        component_losses = dict.fromkeys(component_losses, 1.0)
        structural_loss = 10.0
    elif state_step == 1000:
        structural_loss = 3.0
        metrics = {
            "mean_giou": 0.50 if strict_boundaries else 0.51,
            "box_l1": 0.10 if strict_boundaries else 0.09,
            "mask_dice": 0.60 if strict_boundaries else 0.61,
            "objectness_f1": 0.80 if strict_boundaries else 0.81,
            "top8_relevance_recall": 0.95 if strict_boundaries else 0.96,
            "temporal_retrieval": 0.80 if strict_boundaries else 0.81,
            "temporal_retrieval_chance": 0.20,
            "id_switch_rate": 0.10 if strict_boundaries else 0.09,
        }
        if strict_boundaries:
            structured_rms = [0.95, 1.05] * 32

    sample_ids = [f"sample-{ordinal}" for ordinal in range(512)]
    evaluation_fingerprint = hashlib.sha256("\n".join(sample_ids).encode("utf-8")).hexdigest()
    return {
        "version": 2,
        "config": "torfa_pi05_libero_stage1",
        "checkpoint": "init" if state_step == 0 else f"checkpoint-{state_step}",
        "state_step": state_step,
        "trainable_params": fingerprint,
        "git_commit": "a" * 40,
        "seed": 42,
        "batch_size": 8,
        "manifest_fingerprint": "b" * 64,
        "evaluation_fingerprint": evaluation_fingerprint,
        "index_sha256": "d" * 64,
        "windows": [{"ordinal": ordinal, "sample_id": sample_ids[ordinal], "flow_mse": 1.0} for ordinal in range(512)],
        "aggregate": {
            "flow_mse": 1.0,
            "structure": {
                "losses": {**component_losses, "structural": structural_loss},
                "metrics": metrics,
                "rms": {
                    "residual_rms": _rms([0.0] * 64),
                    "structured_rms": _rms(structured_rms),
                },
                "totals": {"box_count": 1.0},
            },
        },
    }


def _metric(state_step: int, *, boundary_gradients: bool = False):
    if boundary_gradients:
        grad_norm = 50.0
    elif state_step <= 20:
        grad_norm = 10.0
    elif state_step <= 80:
        grad_norm = 5.0
    else:
        grad_norm = 1.0
    return {
        "loss": 1.0,
        "grad_norm": grad_norm,
        "param_norm": 1.0,
        "torfa_box_l1_loss": 1.0,
        "torfa_box_giou_loss": 1.0,
        "torfa_objectness_loss": 1.0,
        "torfa_mask_bce_loss": 1.0,
        "torfa_mask_dice_loss": 1.0,
        "torfa_tracking_loss": 1.0,
        "torfa_relevance_loss": 1.0,
        "torfa_structural_loss": 1.0,
        "torfa_residual_rms": 0.0,
        "torfa_structured_rms": 1.0,
        "torfa_flow_loss": 0.0,
        "torfa_total_loss": 1.0,
    }


def _training_records(steps: int, *, boundary_gradients: bool = False):
    state0 = _fingerprint("1")
    state100 = _fingerprint("2")
    final = state100 if steps == 100 else _fingerprint("3")
    records = [
        {
            "schema": _evidence.TRAINING_EVIDENCE_SCHEMA,
            "version": 1,
            "record": "run",
            "config": "torfa_pi05_libero_stage1",
            "exp_name": f"stage1-{steps}",
            "git_commit": "a" * 40,
            "seed": 42,
            "batch_size": 8,
            "log_interval": 1,
            "num_train_steps": steps,
            "start_step": 0,
            "manifest_fingerprint": "b" * 64,
            "evaluation_fingerprint": hashlib.sha256(
                "\n".join(f"sample-{ordinal}" for ordinal in range(512)).encode("utf-8")
            ).hexdigest(),
            "index_sha256": "d" * 64,
        },
        {
            "schema": _evidence.TRAINING_EVIDENCE_SCHEMA,
            "version": 1,
            "record": "params",
            "state_step": 0,
            "milestones": ["state0"],
            "trainable_params": state0,
        },
    ]
    for state_step in range(1, steps + 1):
        records.append(
            {
                "schema": _evidence.TRAINING_EVIDENCE_SCHEMA,
                "version": 1,
                "record": "metrics",
                "step": state_step - 1,
                "state_step": state_step,
                "metrics": _metric(state_step, boundary_gradients=boundary_gradients),
            }
        )
        if state_step in (100, steps):
            milestones = []
            if state_step == 100:
                milestones.append("state100")
            if state_step == steps:
                milestones.append("final")
            records.append(
                {
                    "schema": _evidence.TRAINING_EVIDENCE_SCHEMA,
                    "version": 1,
                    "record": "params",
                    "state_step": state_step,
                    "milestones": milestones,
                    "trainable_params": state100 if state_step == 100 else final,
                }
            )
    records.append(
        {
            "schema": _evidence.TRAINING_EVIDENCE_SCHEMA,
            "version": 1,
            "record": "complete",
            "state_step": steps,
            "metric_count": steps,
            "params_state_steps": [0, 100] if steps == 100 else [0, 100, steps],
            "final_trainable_params": final,
        }
    )
    return records


def _write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def _write_jsonl(path, records):
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


def _inputs(tmp_path, gate_step: int, *, strict_boundaries: bool = False, boundary_gradients: bool = False):
    anchor = tmp_path / "anchor.json"
    candidate = tmp_path / "candidate.json"
    evidence = tmp_path / f"evidence-{gate_step}.jsonl"
    _write_json(anchor, _evaluation(0, _fingerprint("1")))
    _write_json(
        candidate,
        _evaluation(gate_step, _fingerprint("2" if gate_step == 100 else "3"), strict_boundaries=strict_boundaries),
    )
    _write_jsonl(evidence, _training_records(gate_step, boundary_gradients=boundary_gradients))
    return anchor, candidate, evidence


def _reference_100_gate(tmp_path, anchor, *, state100_digit: str = "2", change_first_loss: bool = False):
    candidate = tmp_path / "candidate-100.json"
    evidence = tmp_path / "reference-100.jsonl"
    gate = tmp_path / "reference-100-gate.json"
    state100 = _fingerprint(state100_digit)
    records = _training_records(100)
    records[-2]["trainable_params"] = state100
    records[-1]["final_trainable_params"] = state100
    if change_first_loss:
        records[2]["metrics"]["loss"] = 2.0
    _write_json(candidate, _evaluation(100, state100))
    _write_jsonl(evidence, records)
    result = check_stage1_gate.check_stage1_gate(
        gate_step=100,
        anchor_eval_path=anchor,
        candidate_eval_path=candidate,
        training_evidence_path=evidence,
    )
    assert result["status"] == "PASS"
    _write_json(gate, result)
    return evidence, gate


def test_stage100_inclusive_boundaries_pass(tmp_path):
    anchor, candidate, evidence = _inputs(tmp_path, 100)
    result = check_stage1_gate.check_stage1_gate(
        gate_step=100,
        anchor_eval_path=anchor,
        candidate_eval_path=candidate,
        training_evidence_path=evidence,
    )
    assert result["status"] == "PASS"
    assert result["promotion_eligible"]
    assert result["failed_check_ids"] == []
    assert set(result["evidence_files"]) == {"anchor_eval", "candidate_eval", "training"}
    assert all(check["passed"] for check in result["checks"])


def test_stage100_strict_gradient_boundaries_fail(tmp_path):
    anchor, candidate, evidence = _inputs(tmp_path, 100, boundary_gradients=True)
    result = check_stage1_gate.check_stage1_gate(
        gate_step=100,
        anchor_eval_path=anchor,
        candidate_eval_path=candidate,
        training_evidence_path=evidence,
    )
    failed = {check["name"] for check in result["checks"] if not check["passed"]}
    assert result["status"] == "FAIL"
    assert failed == {"grad_norm_last20_median", "grad_norm_last20_p95"}


def test_stage1000_strict_metric_boundaries_fail_but_rms_endpoints_pass(tmp_path):
    anchor, candidate, evidence = _inputs(tmp_path, 1000, strict_boundaries=True)
    candidate_document = json.loads(candidate.read_text())
    structured_rms = candidate_document["aggregate"]["structure"]["rms"]["structured_rms"]
    structured_rms["batches"][0] = 0.0
    structured_rms["mean"] = float(np.mean(structured_rms["batches"]))
    _write_json(candidate, candidate_document)
    reference, reference_gate = _reference_100_gate(tmp_path, anchor)
    result = check_stage1_gate.check_stage1_gate(
        gate_step=1000,
        anchor_eval_path=anchor,
        candidate_eval_path=candidate,
        training_evidence_path=evidence,
        reference_100_evidence_path=reference,
        reference_100_gate_path=reference_gate,
    )
    checks = {check["name"]: check["passed"] for check in result["checks"]}
    assert result["status"] == "FAIL"
    assert checks["structural_loss"]
    assert checks["structured_rms_batches"]
    assert checks["residual_rms_batches"]
    assert not checks["mean_giou"]
    assert not checks["box_l1"]
    assert not checks["id_switch_rate"]


def test_stage1000_reproduction_mismatch_is_fail_not_invalid(tmp_path, capsys):
    anchor, candidate, evidence = _inputs(tmp_path, 1000)
    reference, reference_gate = _reference_100_gate(tmp_path, anchor, state100_digit="4", change_first_loss=True)
    exit_code = check_stage1_gate.main(
        [
            "--gate-step",
            "1000",
            "--anchor-eval",
            str(anchor),
            "--candidate-eval",
            str(candidate),
            "--training-evidence",
            str(evidence),
            "--reference-100-evidence",
            str(reference),
            "--reference-100-gate",
            str(reference_gate),
        ]
    )
    result = json.loads(capsys.readouterr().out)
    assert exit_code == check_stage1_gate.EXIT_FAIL
    assert result["status"] == "FAIL"
    assert {"state100_trainable_reproduction", "first100_raw_metrics_reproduction"} <= set(result["failed_check_ids"])


def test_stage1000_rejects_nonpassing_reference_gate(tmp_path, capsys):
    anchor, candidate, evidence = _inputs(tmp_path, 1000)
    reference, reference_gate = _reference_100_gate(tmp_path, anchor)
    gate_document = json.loads(reference_gate.read_text())
    gate_document["status"] = "FAIL"
    gate_document["promotion_eligible"] = False
    _write_json(reference_gate, gate_document)
    exit_code = check_stage1_gate.main(
        [
            "--gate-step",
            "1000",
            "--anchor-eval",
            str(anchor),
            "--candidate-eval",
            str(candidate),
            "--training-evidence",
            str(evidence),
            "--reference-100-evidence",
            str(reference),
            "--reference-100-gate",
            str(reference_gate),
        ]
    )
    result = json.loads(capsys.readouterr().out)
    assert exit_code == check_stage1_gate.EXIT_INVALID
    assert result["status"] == "INVALID"


def test_malformed_json_returns_invalid_schema(tmp_path, capsys):
    anchor, candidate, evidence = _inputs(tmp_path, 100)
    anchor.write_text('{"version": 2', encoding="utf-8")
    exit_code = check_stage1_gate.main(
        [
            "--gate-step",
            "100",
            "--anchor-eval",
            str(anchor),
            "--candidate-eval",
            str(candidate),
            "--training-evidence",
            str(evidence),
        ]
    )
    result = json.loads(capsys.readouterr().out)
    assert exit_code == check_stage1_gate.EXIT_INVALID
    assert result["schema"] == check_stage1_gate.RESULT_SCHEMA
    assert result["status"] == "INVALID"


def test_identity_mismatch_returns_invalid(tmp_path, capsys):
    anchor, candidate, evidence = _inputs(tmp_path, 100)
    candidate_document = json.loads(candidate.read_text())
    candidate_document["git_commit"] = "e" * 40
    _write_json(candidate, candidate_document)
    exit_code = check_stage1_gate.main(
        [
            "--gate-step",
            "100",
            "--anchor-eval",
            str(anchor),
            "--candidate-eval",
            str(candidate),
            "--training-evidence",
            str(evidence),
        ]
    )
    result = json.loads(capsys.readouterr().out)
    assert exit_code == check_stage1_gate.EXIT_INVALID
    assert result["status"] == "INVALID"


def test_sample_ids_are_unique_and_fingerprint_bound(tmp_path):
    anchor, candidate, evidence = _inputs(tmp_path, 100)
    candidate_document = json.loads(candidate.read_text())
    candidate_document["windows"][1]["sample_id"] = candidate_document["windows"][0]["sample_id"]
    sample_ids = [window["sample_id"] for window in candidate_document["windows"]]
    candidate_document["evaluation_fingerprint"] = hashlib.sha256("\n".join(sample_ids).encode("utf-8")).hexdigest()
    _write_json(candidate, candidate_document)
    with pytest.raises(check_stage1_gate.InvalidEvidenceError, match="unique"):
        check_stage1_gate.check_stage1_gate(
            gate_step=100,
            anchor_eval_path=anchor,
            candidate_eval_path=candidate,
            training_evidence_path=evidence,
        )


def test_training_evidence_requires_log_interval_one(tmp_path):
    anchor, candidate, evidence = _inputs(tmp_path, 100)
    records = [json.loads(line) for line in evidence.read_text().splitlines()]
    records[0]["log_interval"] = 2
    _write_jsonl(evidence, records)
    with pytest.raises(check_stage1_gate.InvalidEvidenceError, match="log_interval"):
        check_stage1_gate.check_stage1_gate(
            gate_step=100,
            anchor_eval_path=anchor,
            candidate_eval_path=candidate,
            training_evidence_path=evidence,
        )
