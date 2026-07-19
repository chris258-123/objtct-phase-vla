import dataclasses
import hashlib
import json
import pathlib

import flax.nnx as nnx
import numpy as np
import pytest

from openpi.training import config as _config
from openpi.training import evidence as _evidence
from scripts import check_stage1_gate

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
_MANIFEST = json.loads((_REPO_ROOT / "protocol/manifests/libero_plus_seed42.json").read_text())
_SAMPLE_IDS = tuple(_MANIFEST["evaluation_sample_ids"])
_GIT_COMMIT = "a" * 40
_NORM_STATS_SHA256 = "b3a44bb2810436fb62917decaea58bd4d9110255df527dea21e8fd40c960bd84"
_DIRTY_FILE_SHA256 = {"uv.lock": "4f70e5e921c973ca3160c769fce446ebe9ddd3d5497bc0bcfe7978fa74ac246c"}
_INITIAL_TRAINABLE = {
    "sha256": "1e605939e03558e15f28f4a210dc4e2d6f2f7634390197414efbfc6fa6d36e94",
    "leaf_count": 19,
    "element_count": 25_235_468,
    "byte_count": 100_941_872,
}
_FROZEN = {
    "sha256": "73f4d57ea6d00f130197c5e4fa113f9c50b691f9e397c5c0283efa13918efd35",
    "leaf_count": 66,
    "element_count": 3_387_031_312,
    "byte_count": 6_774_062_624,
}
_INITIAL_FULL_SHA256 = "aed89724abec7be93d9c4dc6b0a4b8d054ba0c0eb0e08fccb578ca8666991728"


def _fingerprint(scope: str, sha256: str, counts: dict[str, int]):
    return {
        "schema": _evidence.TRAINABLE_PARAMS_SCHEMA,
        "version": 1,
        "algorithm": "sha256",
        "scope": scope,
        "sha256": sha256,
        "leaf_count": counts["leaf_count"],
        "element_count": counts["element_count"],
        "byte_count": counts["byte_count"],
    }


def _trainable(digit: str | None = None):
    sha256 = _INITIAL_TRAINABLE["sha256"] if digit is None else digit * 64
    return _fingerprint("trainable", sha256, _INITIAL_TRAINABLE)


def _frozen():
    return _fingerprint("frozen", _FROZEN["sha256"], _FROZEN)


def _full(trainable):
    counts = {name: trainable[name] + _FROZEN[name] for name in ("leaf_count", "element_count", "byte_count")}
    digest = (
        _INITIAL_FULL_SHA256
        if trainable["sha256"] == _INITIAL_TRAINABLE["sha256"]
        else hashlib.sha256(f"{trainable['sha256']}:{_FROZEN['sha256']}".encode()).hexdigest()
    )
    return _fingerprint("full", digest, counts)


def _rms(values):
    values = [float(value) for value in values]
    return {"batches": values, "mean": float(np.mean(values)), "max": max(values)}


def _metric_totals(expected):
    count = 100.0
    objectness_tp = float(round(expected["objectness_f1"] * count))
    objectness_error = count - objectness_tp
    return {
        "box_l1_sum": expected["box_l1"] * count,
        "box_count": count,
        "giou_sum": expected["mean_giou"] * count,
        "mask_dice_sum": expected["mask_dice"] * count,
        "mask_count": count,
        "objectness_tp": objectness_tp,
        "objectness_fp": objectness_error,
        "objectness_fn": objectness_error,
        "relevance_recalled": float(round(expected["top8_relevance_recall"] * count)),
        "relevance_count": count,
        "temporal_retrieval_correct": float(round(expected["temporal_retrieval"] * count)),
        "temporal_retrieval_count": count,
        "temporal_retrieval_chance_sum": expected["temporal_retrieval_chance"] * count,
        "id_switches": float(round(expected["id_switch_rate"] * count)),
        "id_switch_count": count,
    }


def _metrics_from_totals(totals):
    return {
        "box_l1": totals["box_l1_sum"] / totals["box_count"],
        "mean_giou": totals["giou_sum"] / totals["box_count"],
        "mask_dice": totals["mask_dice_sum"] / totals["mask_count"],
        "objectness_f1": 2.0
        * totals["objectness_tp"]
        / (2.0 * totals["objectness_tp"] + totals["objectness_fp"] + totals["objectness_fn"]),
        "top8_relevance_recall": totals["relevance_recalled"] / totals["relevance_count"],
        "temporal_retrieval": totals["temporal_retrieval_correct"] / totals["temporal_retrieval_count"],
        "temporal_retrieval_chance": totals["temporal_retrieval_chance_sum"] / totals["temporal_retrieval_count"],
        "id_switch_rate": totals["id_switches"] / totals["id_switch_count"],
    }


def _evaluation(state_step: int, trainable, *, strict_boundaries: bool = False):
    component_losses = {
        "box_l1": 0.9,
        "box_giou": 0.9,
        "objectness": 0.9,
        "mask_bce": 0.9,
        "mask_dice": 0.9,
        "tracking": 1.1,
        "relevance": 1.1,
    }
    expected_metrics = {
        "mean_giou": 0.0,
        "box_l1": 0.35,
        "mask_dice": 0.15,
        "objectness_f1": 0.40,
        "top8_relevance_recall": 0.75,
        "temporal_retrieval": 0.20,
        "temporal_retrieval_chance": 0.10,
        "id_switch_rate": 0.5,
    }
    structural_loss = 8.22
    structured_rms = [1.0] * 64
    if state_step == 0:
        component_losses = dict.fromkeys(component_losses, 1.0)
        structural_loss = 10.0
    elif state_step == 1000:
        structural_loss = 3.0
        expected_metrics = {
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

    totals = _metric_totals(expected_metrics)
    loss_batches = {
        name: _rms([value] * 64) for name, value in {**component_losses, "structural": structural_loss}.items()
    }
    losses = {name: summary["mean"] for name, summary in loss_batches.items()}
    flow_values = [1.0] * len(_SAMPLE_IDS)
    return {
        "version": 3,
        "config": "torfa_pi05_libero_stage1",
        "checkpoint": "init" if state_step == 0 else f"checkpoint-{state_step}",
        "state_step": state_step,
        "trainable_params": trainable,
        "frozen_params": _frozen(),
        "full_params": _full(trainable),
        "git_commit": _GIT_COMMIT,
        "seed": 42,
        "batch_size": 8,
        "dirty_files": ["uv.lock"],
        "dirty_file_sha256": _DIRTY_FILE_SHA256,
        "norm_stats_sha256": _NORM_STATS_SHA256,
        "manifest_fingerprint": _MANIFEST["manifest_fingerprint"],
        "evaluation_fingerprint": _MANIFEST["evaluation_fingerprint"],
        "index_sha256": _MANIFEST["index_sha256"],
        "windows": [
            {"ordinal": ordinal, "sample_id": sample_id, "flow_mse": flow_values[ordinal]}
            for ordinal, sample_id in enumerate(_SAMPLE_IDS)
        ],
        "aggregate": {
            "flow_mse": float(np.mean(flow_values)),
            "structure": {
                "losses": losses,
                "loss_batches": loss_batches,
                "metrics": _metrics_from_totals(totals),
                "rms": {
                    "residual_rms": _rms([0.0] * 64),
                    "structured_rms": _rms(structured_rms),
                },
                "totals": totals,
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


def _stage1_config(steps, evidence_path, config_transform=None):
    config = dataclasses.replace(
        _config.get_config("torfa_pi05_libero_stage1"),
        exp_name=f"stage1-{steps}",
        checkpoint_base_dir=str(evidence_path.parent / "checkpoints"),
        evidence_path=str(evidence_path.resolve()),
        seed=42,
        batch_size=8,
        num_workers=0,
        num_train_steps=steps,
        log_interval=1,
        save_interval=steps,
        keep_period=5000,
        overwrite=False,
        resume=False,
        wandb_enabled=False,
        fsdp_devices=1,
    )
    return config if config_transform is None else config_transform(config)


def _training_records(
    steps: int,
    evidence_path,
    *,
    boundary_gradients: bool = False,
    state100_digit: str = "2",
    change_first_loss: bool = False,
    config_transform=None,
):
    state0 = _trainable()
    state100 = _trainable(state100_digit)
    final = state100 if steps == 100 else _trainable("3")
    config = _stage1_config(steps, evidence_path, config_transform)
    resolved_config, resolved_config_sha256 = _evidence.resolved_train_config(config)
    records = [
        {
            "schema": _evidence.TRAINING_EVIDENCE_SCHEMA,
            "version": 2,
            "record": "run",
            "config": config.name,
            "exp_name": config.exp_name,
            "git_commit": _GIT_COMMIT,
            "seed": 42,
            "batch_size": 8,
            "log_interval": 1,
            "num_train_steps": steps,
            "start_step": 0,
            "manifest_fingerprint": _MANIFEST["manifest_fingerprint"],
            "evaluation_fingerprint": _MANIFEST["evaluation_fingerprint"],
            "index_sha256": _MANIFEST["index_sha256"],
            "evidence_path": str(evidence_path.resolve()),
            "resolved_config": resolved_config,
            "resolved_config_sha256": resolved_config_sha256,
            "dirty_files": ["uv.lock"],
            "dirty_file_sha256": _DIRTY_FILE_SHA256,
            "norm_stats_sha256": _NORM_STATS_SHA256,
        },
        {
            "schema": _evidence.TRAINING_EVIDENCE_SCHEMA,
            "version": 2,
            "record": "params",
            "state_step": 0,
            "milestones": ["state0"],
            "trainable_params": state0,
            "frozen_params": _frozen(),
            "full_params": _full(state0),
        },
    ]
    for state_step in range(1, steps + 1):
        metric = _metric(state_step, boundary_gradients=boundary_gradients)
        if change_first_loss and state_step == 1:
            metric["loss"] = 2.0
        records.append(
            {
                "schema": _evidence.TRAINING_EVIDENCE_SCHEMA,
                "version": 2,
                "record": "metrics",
                "step": state_step - 1,
                "state_step": state_step,
                "metrics": metric,
            }
        )
        if state_step in (100, steps):
            milestones = []
            if state_step == 100:
                milestones.append("state100")
            if state_step == steps:
                milestones.append("final")
            params = state100 if state_step == 100 else final
            record = {
                "schema": _evidence.TRAINING_EVIDENCE_SCHEMA,
                "version": 2,
                "record": "params",
                "state_step": state_step,
                "milestones": milestones,
                "trainable_params": params,
            }
            if "final" in milestones:
                record["frozen_params"] = _frozen()
                record["full_params"] = _full(params)
            records.append(record)
    records.append(
        {
            "schema": _evidence.TRAINING_EVIDENCE_SCHEMA,
            "version": 2,
            "record": "complete",
            "state_step": steps,
            "metric_count": steps,
            "params_state_steps": [0, 100] if steps == 100 else [0, 100, steps],
            "final_trainable_params": final,
            "final_frozen_params": _frozen(),
            "final_full_params": _full(final),
        }
    )
    return records


def _write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


def _write_jsonl(path, records):
    path.write_text("".join(json.dumps(record, sort_keys=True) + "\n" for record in records), encoding="utf-8")


def _inputs(
    tmp_path,
    gate_step: int,
    *,
    strict_boundaries: bool = False,
    boundary_gradients: bool = False,
    config_transform=None,
):
    anchor = tmp_path / "anchor.json"
    candidate = tmp_path / f"candidate-{gate_step}.json"
    evidence = tmp_path / f"evidence-{gate_step}.jsonl"
    _write_json(anchor, _evaluation(0, _trainable()))
    candidate_trainable = _trainable("2" if gate_step == 100 else "3")
    _write_json(candidate, _evaluation(gate_step, candidate_trainable, strict_boundaries=strict_boundaries))
    _write_jsonl(
        evidence,
        _training_records(
            gate_step,
            evidence,
            boundary_gradients=boundary_gradients,
            config_transform=config_transform,
        ),
    )
    return anchor, candidate, evidence


def _reference_100_gate(
    tmp_path,
    anchor,
    *,
    state100_digit: str = "2",
    change_first_loss: bool = False,
):
    candidate = tmp_path / f"reference-candidate-100-{state100_digit}.json"
    evidence = tmp_path / f"reference-100-{state100_digit}.jsonl"
    gate = tmp_path / f"reference-100-gate-{state100_digit}.json"
    state100 = _trainable(state100_digit)
    _write_json(candidate, _evaluation(100, state100))
    _write_jsonl(
        evidence,
        _training_records(
            100,
            evidence,
            state100_digit=state100_digit,
            change_first_loss=change_first_loss,
        ),
    )
    result = check_stage1_gate.check_stage1_gate(
        gate_step=100,
        anchor_eval_path=anchor,
        candidate_eval_path=candidate,
        training_evidence_path=evidence,
    )
    assert result["status"] == "PASS"
    _write_json(gate, result)
    return evidence, candidate, gate


def _stage1000_result(anchor, candidate, evidence, reference):
    reference_evidence, reference_eval, reference_gate = reference
    return check_stage1_gate.check_stage1_gate(
        gate_step=1000,
        anchor_eval_path=anchor,
        candidate_eval_path=candidate,
        training_evidence_path=evidence,
        reference_100_evidence_path=reference_evidence,
        reference_100_eval_path=reference_eval,
        reference_100_gate_path=reference_gate,
    )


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
    assert result["identity"]["state0_frozen_sha256"] == _FROZEN["sha256"]
    assert result["identity"]["norm_stats_sha256"] == _NORM_STATS_SHA256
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
    reference = _reference_100_gate(tmp_path, anchor)
    result = _stage1000_result(anchor, candidate, evidence, reference)

    checks = {check["name"]: check["passed"] for check in result["checks"]}
    assert result["status"] == "FAIL"
    assert checks["structural_loss"]
    assert checks["structured_rms_batches"]
    assert checks["residual_rms_batches"]
    assert not checks["mean_giou"]
    assert not checks["box_l1"]
    assert not checks["id_switch_rate"]


def test_stage1000_passes_with_bound_reference_chain(tmp_path):
    anchor, candidate, evidence = _inputs(tmp_path, 1000)
    reference = _reference_100_gate(tmp_path, anchor)

    result = _stage1000_result(anchor, candidate, evidence, reference)

    assert result["status"] == "PASS"
    assert result["promotion_eligible"]
    assert set(result["evidence_files"]) == {
        "anchor_eval",
        "candidate_eval",
        "training",
        "reference_100",
        "reference_100_eval",
        "reference_100_gate",
    }


def test_stage1000_reproduction_mismatch_is_fail_not_invalid(tmp_path, capsys):
    anchor, candidate, evidence = _inputs(tmp_path, 1000)
    reference = _reference_100_gate(tmp_path, anchor, state100_digit="4", change_first_loss=True)
    reference_evidence, reference_eval, reference_gate = reference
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
            str(reference_evidence),
            "--reference-100-eval",
            str(reference_eval),
            "--reference-100-gate",
            str(reference_gate),
        ]
    )

    result = json.loads(capsys.readouterr().out)
    assert exit_code == check_stage1_gate.EXIT_FAIL
    assert result["status"] == "FAIL"
    assert {"state100_trainable_reproduction", "first100_raw_metrics_reproduction"} <= set(result["failed_check_ids"])


def test_stage1000_requires_passing_reference_gate(tmp_path):
    anchor, candidate, evidence = _inputs(tmp_path, 1000)
    reference_evidence, reference_eval, reference_gate = _reference_100_gate(tmp_path, anchor)
    gate_document = json.loads(reference_gate.read_text())
    gate_document["status"] = "FAIL"
    gate_document["promotion_eligible"] = False
    _write_json(reference_gate, gate_document)

    with pytest.raises(check_stage1_gate.InvalidEvidenceError, match="promotion-eligible PASS"):
        _stage1000_result(anchor, candidate, evidence, (reference_evidence, reference_eval, reference_gate))


def test_malformed_json_returns_invalid_schema(tmp_path, capsys):
    anchor, candidate, evidence = _inputs(tmp_path, 100)
    anchor.write_text('{"version": 3', encoding="utf-8")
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


def test_identity_mismatch_returns_invalid(tmp_path):
    anchor, candidate, evidence = _inputs(tmp_path, 100)
    candidate_document = json.loads(candidate.read_text())
    candidate_document["git_commit"] = "e" * 40
    _write_json(candidate, candidate_document)

    with pytest.raises(check_stage1_gate.InvalidEvidenceError, match="Identity mismatch for git_commit"):
        check_stage1_gate.check_stage1_gate(
            gate_step=100,
            anchor_eval_path=anchor,
            candidate_eval_path=candidate,
            training_evidence_path=evidence,
        )


def test_same_dirty_path_with_different_content_is_invalid(tmp_path):
    anchor, candidate, evidence = _inputs(tmp_path, 100)
    candidate_document = json.loads(candidate.read_text())
    candidate_document["dirty_file_sha256"]["uv.lock"] = "0" * 64
    _write_json(candidate, candidate_document)

    with pytest.raises(check_stage1_gate.InvalidEvidenceError, match="frozen uv.lock content"):
        check_stage1_gate.check_stage1_gate(
            gate_step=100,
            anchor_eval_path=anchor,
            candidate_eval_path=candidate,
            training_evidence_path=evidence,
        )


def test_sample_ids_are_unique_and_fingerprint_bound(tmp_path):
    anchor, candidate, evidence = _inputs(tmp_path, 100)
    candidate_document = json.loads(candidate.read_text())
    candidate_document["windows"][1]["sample_id"] = candidate_document["windows"][0]["sample_id"]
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


@pytest.mark.parametrize(
    "config_transform",
    [
        lambda config: dataclasses.replace(
            config,
            lr_schedule=dataclasses.replace(config.lr_schedule, peak_lr=config.lr_schedule.peak_lr * 2),
        ),
        lambda config: dataclasses.replace(
            config,
            model=dataclasses.replace(config.model, torfa_num_relations=config.model.torfa_num_relations + 1),
        ),
        lambda config: dataclasses.replace(config, data=dataclasses.replace(config.data, split="validation")),
        lambda config: dataclasses.replace(config, freeze_filter=nnx.Nothing),
    ],
    ids=["learning-rate", "model", "data-split", "freeze-filter"],
)
def test_resolved_config_rejects_stage1_contract_overrides(tmp_path, config_transform):
    anchor, candidate, evidence = _inputs(tmp_path, 100, config_transform=config_transform)

    with pytest.raises(check_stage1_gate.InvalidEvidenceError, match="frozen Stage 1 contract"):
        check_stage1_gate.check_stage1_gate(
            gate_step=100,
            anchor_eval_path=anchor,
            candidate_eval_path=candidate,
            training_evidence_path=evidence,
        )


def test_resolved_config_sha_tamper_is_invalid(tmp_path):
    anchor, candidate, evidence = _inputs(tmp_path, 100)
    records = [json.loads(line) for line in evidence.read_text().splitlines()]
    records[0]["resolved_config"]["value"]["fields"]["batch_size"] = 16
    _write_jsonl(evidence, records)

    with pytest.raises(check_stage1_gate.InvalidEvidenceError, match="does not match resolved_config"):
        check_stage1_gate.check_stage1_gate(
            gate_step=100,
            anchor_eval_path=anchor,
            candidate_eval_path=candidate,
            training_evidence_path=evidence,
        )


@pytest.mark.parametrize("field", ["sha256", "element_count"])
def test_frozen_fingerprint_tamper_is_invalid(tmp_path, field):
    anchor, candidate, evidence = _inputs(tmp_path, 100)
    document = json.loads(anchor.read_text())
    document["frozen_params"][field] = "0" * 64 if field == "sha256" else _FROZEN[field] + 1
    if field == "element_count":
        document["full_params"][field] += 1
    _write_json(anchor, document)

    with pytest.raises(check_stage1_gate.InvalidEvidenceError, match="frozen protocol value"):
        check_stage1_gate.check_stage1_gate(
            gate_step=100,
            anchor_eval_path=anchor,
            candidate_eval_path=candidate,
            training_evidence_path=evidence,
        )


def test_aggregate_flow_is_recomputed_from_raw_windows(tmp_path):
    anchor, candidate, evidence = _inputs(tmp_path, 100)
    document = json.loads(candidate.read_text())
    document["aggregate"]["flow_mse"] = 2.0
    _write_json(candidate, document)

    with pytest.raises(check_stage1_gate.InvalidEvidenceError, match="512 window values"):
        check_stage1_gate.check_stage1_gate(
            gate_step=100,
            anchor_eval_path=anchor,
            candidate_eval_path=candidate,
            training_evidence_path=evidence,
        )


@pytest.mark.parametrize("tamper", ["value", "missing"])
def test_structural_metrics_require_complete_raw_totals(tmp_path, tamper):
    anchor, candidate, evidence = _inputs(tmp_path, 100)
    document = json.loads(candidate.read_text())
    totals = document["aggregate"]["structure"]["totals"]
    if tamper == "value":
        totals["giou_sum"] += 1.0
    else:
        totals.pop("giou_sum")
    _write_json(candidate, document)

    with pytest.raises(check_stage1_gate.InvalidEvidenceError, match="totals|does not match"):
        check_stage1_gate.check_stage1_gate(
            gate_step=100,
            anchor_eval_path=anchor,
            candidate_eval_path=candidate,
            training_evidence_path=evidence,
        )


def test_structural_losses_are_recomputed_from_raw_batches(tmp_path):
    anchor, candidate, evidence = _inputs(tmp_path, 100)
    document = json.loads(candidate.read_text())
    document["aggregate"]["structure"]["losses"]["structural"] += 0.1
    _write_json(candidate, document)

    with pytest.raises(check_stage1_gate.InvalidEvidenceError, match="64 batches"):
        check_stage1_gate.check_stage1_gate(
            gate_step=100,
            anchor_eval_path=anchor,
            candidate_eval_path=candidate,
            training_evidence_path=evidence,
        )


@pytest.mark.parametrize(
    ("path", "value", "error"),
    [
        (("windows", 0, "flow_mse"), -1.0, "non-negative"),
        (("aggregate", "structure", "loss_batches", "structural", "batches", 0), -1.0, "non-negative"),
        (("aggregate", "structure", "rms", "structured_rms", "batches", 0), -1.0, "non-negative"),
        (("aggregate", "structure", "totals", "box_l1_sum"), -1.0, "non-negative"),
        (("aggregate", "structure", "totals", "box_count"), 1.5, "integer-valued"),
        (("aggregate", "structure", "totals", "giou_sum"), 101.0, "within"),
        (("aggregate", "structure", "totals", "mask_dice_sum"), 101.0, "within"),
        (("aggregate", "structure", "totals", "objectness_fp"), -1.0, "non-negative"),
        (("aggregate", "structure", "totals", "objectness_tp"), 0.5, "integer-valued"),
        (("aggregate", "structure", "totals", "relevance_recalled"), 101.0, "cannot exceed"),
        (("aggregate", "structure", "totals", "temporal_retrieval_correct"), 101.0, "cannot exceed"),
        (("aggregate", "structure", "totals", "temporal_retrieval_chance_sum"), 101.0, "within"),
        (("aggregate", "structure", "totals", "id_switches"), 101.0, "cannot exceed"),
    ],
)
def test_eval_raw_evidence_must_stay_in_its_physical_domain(tmp_path, path, value, error):
    anchor, candidate, evidence = _inputs(tmp_path, 100)
    document = json.loads(candidate.read_text())
    target = document
    for part in path[:-1]:
        target = target[part]
    target[path[-1]] = value
    _write_json(candidate, document)

    with pytest.raises(check_stage1_gate.InvalidEvidenceError, match=error):
        check_stage1_gate.check_stage1_gate(
            gate_step=100,
            anchor_eval_path=anchor,
            candidate_eval_path=candidate,
            training_evidence_path=evidence,
        )


@pytest.mark.parametrize("tamper", ["missing", "altered"])
def test_stage1000_rejects_incomplete_reference_check_ids(tmp_path, tamper):
    anchor, candidate, evidence = _inputs(tmp_path, 1000)
    reference_evidence, reference_eval, reference_gate = _reference_100_gate(tmp_path, anchor)
    gate_document = json.loads(reference_gate.read_text())
    if tamper == "missing":
        gate_document["checks"].pop()
    else:
        gate_document["checks"][0]["name"] = "renamed-check"
    _write_json(reference_gate, gate_document)

    with pytest.raises(check_stage1_gate.InvalidEvidenceError, match="exact Stage 100 check set"):
        _stage1000_result(anchor, candidate, evidence, (reference_evidence, reference_eval, reference_gate))


def test_stage1000_requires_reference_eval(tmp_path):
    anchor, candidate, evidence = _inputs(tmp_path, 1000)
    reference_evidence, _, reference_gate = _reference_100_gate(tmp_path, anchor)

    with pytest.raises(check_stage1_gate.InvalidEvidenceError, match="--reference-100-eval"):
        check_stage1_gate.check_stage1_gate(
            gate_step=1000,
            anchor_eval_path=anchor,
            candidate_eval_path=candidate,
            training_evidence_path=evidence,
            reference_100_evidence_path=reference_evidence,
            reference_100_gate_path=reference_gate,
        )


def test_stage1000_binds_reference_eval_file_hash(tmp_path):
    anchor, candidate, evidence = _inputs(tmp_path, 1000)
    reference_evidence, reference_eval, reference_gate = _reference_100_gate(tmp_path, anchor)
    document = json.loads(reference_eval.read_text())
    document["checkpoint"] = "same-state-different-file"
    _write_json(reference_eval, document)

    with pytest.raises(check_stage1_gate.InvalidEvidenceError, match="candidate evaluation hash differs"):
        _stage1000_result(anchor, candidate, evidence, (reference_evidence, reference_eval, reference_gate))


def test_stage1000_independently_recomputes_reference_gate(tmp_path):
    anchor, candidate, evidence = _inputs(tmp_path, 1000)
    reference_evidence, reference_eval, reference_gate = _reference_100_gate(tmp_path, anchor)
    document = json.loads(reference_eval.read_text())
    loss_batches = _rms([9.0] * 64)
    document["aggregate"]["structure"]["loss_batches"]["structural"] = loss_batches
    document["aggregate"]["structure"]["losses"]["structural"] = loss_batches["mean"]
    _write_json(reference_eval, document)
    gate_document = json.loads(reference_gate.read_text())
    gate_document["evidence_files"]["candidate_eval"] = hashlib.sha256(reference_eval.read_bytes()).hexdigest()
    _write_json(reference_gate, gate_document)

    with pytest.raises(check_stage1_gate.InvalidEvidenceError, match="no longer passes"):
        _stage1000_result(anchor, candidate, evidence, (reference_evidence, reference_eval, reference_gate))
