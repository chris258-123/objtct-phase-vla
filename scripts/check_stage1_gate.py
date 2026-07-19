#!/usr/bin/env python3
"""Validate preregistered TORFA Stage 1 promotion evidence."""

import argparse
import dataclasses
import hashlib
import json
import math
import pathlib
import re
import statistics
import sys
from typing import Any

import numpy as np

from openpi.training import config as _config
from openpi.training import evidence as _evidence

RESULT_SCHEMA = "openpi.stage1-gate-result-v2"
EXIT_PASS = 0
EXIT_FAIL = 1
EXIT_INVALID = 2
EXIT_INTERNAL = 3

_CONFIG = "torfa_pi05_libero_stage1"
_OUTPUT_CONFIG_FIELDS = frozenset({"exp_name", "checkpoint_base_dir", "evidence_path"})
_MANIFEST_FINGERPRINT = "fa91f0cff76fde4247f2a63a919f731900b4f747e4240128e8a761d7c220a10f"
_EVALUATION_FINGERPRINT = "d5acbfca866ff1d713ce544f044394d3ece63e19db41c45fd28abb924eac9c73"
_INDEX_SHA256 = "1aeed04a1926d8bc3b29e2a181f76594e224a80b4299cb34c75c936ffc2b0698"
_NORM_STATS_SHA256 = "b3a44bb2810436fb62917decaea58bd4d9110255df527dea21e8fd40c960bd84"
_DIRTY_FILE_SHA256 = {"uv.lock": "4f70e5e921c973ca3160c769fce446ebe9ddd3d5497bc0bcfe7978fa74ac246c"}
_INITIAL_TRAINABLE_FINGERPRINT = {
    "sha256": "1e605939e03558e15f28f4a210dc4e2d6f2f7634390197414efbfc6fa6d36e94",
    "leaf_count": 19,
    "element_count": 25_235_468,
    "byte_count": 100_941_872,
}
_FROZEN_FINGERPRINT = {
    "sha256": "73f4d57ea6d00f130197c5e4fa113f9c50b691f9e397c5c0283efa13918efd35",
    "leaf_count": 66,
    "element_count": 3_387_031_312,
    "byte_count": 6_774_062_624,
}
_INITIAL_FULL_FINGERPRINT = {
    "sha256": "aed89724abec7be93d9c4dc6b0a4b8d054ba0c0eb0e08fccb578ca8666991728",
    "leaf_count": 85,
    "element_count": 3_412_266_780,
    "byte_count": 6_875_004_496,
}
_COMPONENT_LOSSES = ("box_l1", "box_giou", "objectness", "mask_bce", "mask_dice", "tracking", "relevance")
_LOSS_NAMES = (*_COMPONENT_LOSSES, "structural")
_METRICS = (
    "mean_giou",
    "box_l1",
    "mask_dice",
    "objectness_f1",
    "top8_relevance_recall",
    "temporal_retrieval",
    "temporal_retrieval_chance",
    "id_switch_rate",
)
_TRAIN_METRICS = {
    "loss",
    "grad_norm",
    "param_norm",
    "torfa_box_l1_loss",
    "torfa_box_giou_loss",
    "torfa_objectness_loss",
    "torfa_mask_bce_loss",
    "torfa_mask_dice_loss",
    "torfa_tracking_loss",
    "torfa_relevance_loss",
    "torfa_structural_loss",
    "torfa_residual_rms",
    "torfa_structured_rms",
    "torfa_flow_loss",
    "torfa_total_loss",
}
_METRIC_TOTALS = (
    "box_l1_sum",
    "box_count",
    "giou_sum",
    "mask_dice_sum",
    "mask_count",
    "objectness_tp",
    "objectness_fp",
    "objectness_fn",
    "relevance_recalled",
    "relevance_count",
    "temporal_retrieval_correct",
    "temporal_retrieval_count",
    "temporal_retrieval_chance_sum",
    "id_switches",
    "id_switch_count",
)
_STAGE100_CHECK_IDS = (
    "structural_loss",
    "component_losses_improved",
    "component_losses_not_worse_by_over_10pct",
    "mean_giou",
    "box_l1",
    "mask_dice",
    "objectness_f1",
    "top8_relevance_recall",
    "temporal_retrieval_margin",
    "grad_norm_last20_median",
    "grad_norm_last20_p95",
)
_RUN_IDENTITY = (
    "config",
    "git_commit",
    "seed",
    "batch_size",
    "manifest_fingerprint",
    "evaluation_fingerprint",
    "index_sha256",
    "norm_stats_sha256",
    "dirty_files",
    "dirty_file_sha256",
)
_HEX_40 = re.compile(r"[0-9a-f]{40}")
_HEX_64 = re.compile(r"[0-9a-f]{64}")


class InvalidEvidenceError(ValueError):
    pass


def _invalid(message: str) -> None:
    raise InvalidEvidenceError(message)


def _object_no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            _invalid(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def _parse_json(text: str, source: str) -> Any:
    try:
        return json.loads(
            text,
            object_pairs_hook=_object_no_duplicates,
            parse_constant=lambda value: _invalid(f"Non-finite JSON constant {value!r} in {source}"),
        )
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise InvalidEvidenceError(f"Malformed JSON in {source}: {error}") from error


def _load_json(path: str | pathlib.Path) -> dict[str, Any]:
    source = str(path)
    try:
        value = _parse_json(pathlib.Path(path).read_text(encoding="utf-8"), source)
    except (OSError, UnicodeError) as error:
        raise InvalidEvidenceError(f"Cannot read {source}: {error}") from error
    if not isinstance(value, dict):
        _invalid(f"{source} must contain one JSON object")
    return value


def _load_jsonl(path: str | pathlib.Path) -> list[dict[str, Any]]:
    source = str(path)
    try:
        lines = pathlib.Path(path).read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as error:
        raise InvalidEvidenceError(f"Cannot read {source}: {error}") from error
    if not lines or any(not line for line in lines):
        _invalid(f"{source} must contain non-empty JSONL records")
    records = []
    for line_number, line in enumerate(lines, start=1):
        value = _parse_json(line, f"{source}:{line_number}")
        if not isinstance(value, dict):
            _invalid(f"{source}:{line_number} must be a JSON object")
        records.append(value)
    return records


def _number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        _invalid(f"{field} must be a number")
    number = float(value)
    if not math.isfinite(number):
        _invalid(f"{field} must be finite")
    return number


def _integer(value: Any, field: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        _invalid(f"{field} must be an integer >= {minimum}")
    return value


def _nonnegative_number(value: Any, field: str) -> float:
    number = _number(value, field)
    if number < 0:
        _invalid(f"{field} must be non-negative")
    return number


def _count(value: Any, field: str) -> float:
    number = _nonnegative_number(value, field)
    if not number.is_integer():
        _invalid(f"{field} must be integer-valued")
    return number


def _mapping(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        _invalid(f"{field} must be an object")
    return value


def _validate_dirty_provenance(document: dict[str, Any], field: str) -> None:
    if document.get("dirty_files") != _evidence.ALLOWED_DIRTY_FILES:
        _invalid(f"{field}.dirty_files must contain only the known user-owned uv.lock")
    dirty_file_sha256 = _mapping(document.get("dirty_file_sha256"), f"{field}.dirty_file_sha256")
    if dirty_file_sha256 != _DIRTY_FILE_SHA256:
        _invalid(f"{field}.dirty_file_sha256 does not match the frozen uv.lock content")


def _validate_hex(value: Any, field: str, pattern: re.Pattern[str]) -> str:
    if not isinstance(value, str) or pattern.fullmatch(value) is None:
        _invalid(f"{field} has an invalid digest")
    return value


def _validate_fingerprint(value: Any, field: str, *, scope: str) -> dict[str, Any]:
    fingerprint = _mapping(value, field)
    expected = {
        "schema": _evidence.TRAINABLE_PARAMS_SCHEMA,
        "version": 1,
        "algorithm": "sha256",
        "scope": scope,
    }
    for key, expected_value in expected.items():
        if fingerprint.get(key) != expected_value:
            _invalid(f"{field}.{key} must equal {expected_value!r}")
    _validate_hex(fingerprint.get("sha256"), f"{field}.sha256", _HEX_64)
    _integer(fingerprint.get("leaf_count"), f"{field}.leaf_count", minimum=1)
    _integer(fingerprint.get("element_count"), f"{field}.element_count", minimum=1)
    _integer(fingerprint.get("byte_count"), f"{field}.byte_count", minimum=1)
    return fingerprint


def _require_fingerprint_value(fingerprint: dict[str, Any], expected: dict[str, Any], field: str) -> None:
    for name, expected_value in expected.items():
        if fingerprint[name] != expected_value:
            _invalid(f"{field}.{name} must equal the frozen protocol value {expected_value!r}")


def _validate_param_partition(
    trainable: dict[str, Any], frozen: dict[str, Any], full: dict[str, Any], field: str
) -> None:
    for name in ("leaf_count", "element_count", "byte_count"):
        if trainable[name] + frozen[name] != full[name]:
            _invalid(f"{field} trainable/frozen {name} values do not partition the full parameter tree")


def _validate_rms(value: Any, field: str) -> dict[str, Any]:
    summary = _mapping(value, field)
    batches = summary.get("batches")
    if not isinstance(batches, list) or len(batches) != 64:
        _invalid(f"{field}.batches must contain exactly 64 values")
    batch_values = [_nonnegative_number(value, f"{field}.batches[{index}]") for index, value in enumerate(batches)]
    mean = _number(summary.get("mean"), f"{field}.mean")
    maximum = _number(summary.get("max"), f"{field}.max")
    if mean != float(np.mean(batch_values)) or maximum != max(batch_values):
        _invalid(f"{field} summary does not match its batch values")
    return {"batches": batch_values, "mean": mean, "max": maximum}


def _metrics_from_totals(totals: dict[str, float], field: str) -> dict[str, float]:
    discrete_names = (
        "box_count",
        "mask_count",
        "objectness_tp",
        "objectness_fp",
        "objectness_fn",
        "relevance_recalled",
        "relevance_count",
        "temporal_retrieval_correct",
        "temporal_retrieval_count",
        "id_switches",
        "id_switch_count",
    )
    for name in discrete_names:
        _count(totals[name], f"{field}.{name}")
    for count_name in ("box_count", "mask_count", "relevance_count", "temporal_retrieval_count", "id_switch_count"):
        if totals[count_name] <= 0:
            _invalid(f"{field}.{count_name} must be positive")
    _nonnegative_number(totals["box_l1_sum"], f"{field}.box_l1_sum")
    if not -totals["box_count"] <= totals["giou_sum"] <= totals["box_count"]:
        _invalid(f"{field}.giou_sum must be within [-box_count, box_count]")
    if not 0 <= totals["mask_dice_sum"] <= totals["mask_count"]:
        _invalid(f"{field}.mask_dice_sum must be within [0, mask_count]")
    if totals["relevance_recalled"] > totals["relevance_count"]:
        _invalid(f"{field}.relevance_recalled cannot exceed relevance_count")
    if totals["temporal_retrieval_correct"] > totals["temporal_retrieval_count"]:
        _invalid(f"{field}.temporal_retrieval_correct cannot exceed temporal_retrieval_count")
    if not 0 <= totals["temporal_retrieval_chance_sum"] <= totals["temporal_retrieval_count"]:
        _invalid(f"{field}.temporal_retrieval_chance_sum must be within [0, temporal_retrieval_count]")
    if totals["id_switches"] > totals["id_switch_count"]:
        _invalid(f"{field}.id_switches cannot exceed id_switch_count")
    objectness_denominator = 2.0 * totals["objectness_tp"] + totals["objectness_fp"] + totals["objectness_fn"]
    if objectness_denominator <= 0:
        _invalid(f"{field} objectness denominator must be positive")
    return {
        "box_l1": totals["box_l1_sum"] / totals["box_count"],
        "mean_giou": totals["giou_sum"] / totals["box_count"],
        "mask_dice": totals["mask_dice_sum"] / totals["mask_count"],
        "objectness_f1": (2.0 * totals["objectness_tp"]) / objectness_denominator,
        "top8_relevance_recall": totals["relevance_recalled"] / totals["relevance_count"],
        "temporal_retrieval": totals["temporal_retrieval_correct"] / totals["temporal_retrieval_count"],
        "temporal_retrieval_chance": totals["temporal_retrieval_chance_sum"] / totals["temporal_retrieval_count"],
        "id_switch_rate": totals["id_switches"] / totals["id_switch_count"],
    }


def _validate_eval(document: dict[str, Any], field: str, expected_step: int) -> dict[str, Any]:
    if document.get("version") != 3:
        _invalid(f"{field}.version must equal 3")
    if document.get("config") != _CONFIG:
        _invalid(f"{field}.config must equal {_CONFIG!r}")
    if document.get("seed") != 42 or document.get("batch_size") != 8:
        _invalid(f"{field} must use seed 42 and batch size 8")
    if document.get("state_step") != expected_step:
        _invalid(f"{field}.state_step must equal {expected_step}")
    if (document.get("checkpoint") == "init") != (expected_step == 0):
        _invalid(f"{field}.checkpoint is inconsistent with state_step")
    _validate_hex(document.get("git_commit"), f"{field}.git_commit", _HEX_40)
    for name in ("manifest_fingerprint", "evaluation_fingerprint", "index_sha256"):
        _validate_hex(document.get(name), f"{field}.{name}", _HEX_64)
    expected_digests = {
        "manifest_fingerprint": _MANIFEST_FINGERPRINT,
        "evaluation_fingerprint": _EVALUATION_FINGERPRINT,
        "index_sha256": _INDEX_SHA256,
        "norm_stats_sha256": _NORM_STATS_SHA256,
    }
    for name, expected_value in expected_digests.items():
        if document.get(name) != expected_value:
            _invalid(f"{field}.{name} does not match the frozen protocol digest")
    _validate_dirty_provenance(document, field)
    document["trainable_params"] = _validate_fingerprint(
        document.get("trainable_params"), f"{field}.trainable_params", scope="trainable"
    )
    document["frozen_params"] = _validate_fingerprint(
        document.get("frozen_params"), f"{field}.frozen_params", scope="frozen"
    )
    document["full_params"] = _validate_fingerprint(document.get("full_params"), f"{field}.full_params", scope="full")
    _require_fingerprint_value(document["frozen_params"], _FROZEN_FINGERPRINT, f"{field}.frozen_params")
    if expected_step == 0:
        _require_fingerprint_value(
            document["trainable_params"], _INITIAL_TRAINABLE_FINGERPRINT, f"{field}.trainable_params"
        )
        _require_fingerprint_value(document["full_params"], _INITIAL_FULL_FINGERPRINT, f"{field}.full_params")
    _validate_param_partition(document["trainable_params"], document["frozen_params"], document["full_params"], field)

    windows = document.get("windows")
    if not isinstance(windows, list) or len(windows) != 512:
        _invalid(f"{field}.windows must contain exactly 512 records")
    sample_ids = []
    flow_values = []
    for ordinal, window_value in enumerate(windows):
        window = _mapping(window_value, f"{field}.windows[{ordinal}]")
        if window.get("ordinal") != ordinal or not isinstance(window.get("sample_id"), str):
            _invalid(f"{field}.windows[{ordinal}] has an invalid identity")
        sample_ids.append(window["sample_id"])
        flow_values.append(_nonnegative_number(window.get("flow_mse"), f"{field}.windows[{ordinal}].flow_mse"))
    if len(set(sample_ids)) != len(sample_ids):
        _invalid(f"{field}.windows sample IDs must be unique")
    expected_evaluation_fingerprint = hashlib.sha256("\n".join(sample_ids).encode("utf-8")).hexdigest()
    if document["evaluation_fingerprint"] != expected_evaluation_fingerprint:
        _invalid(f"{field}.evaluation_fingerprint does not match ordered sample IDs")

    aggregate = _mapping(document.get("aggregate"), f"{field}.aggregate")
    aggregate_flow = _number(aggregate.get("flow_mse"), f"{field}.aggregate.flow_mse")
    if aggregate_flow != float(np.mean(flow_values)):
        _invalid(f"{field}.aggregate.flow_mse does not match the 512 window values")
    structure = _mapping(aggregate.get("structure"), f"{field}.aggregate.structure")
    losses = _mapping(structure.get("losses"), f"{field}.aggregate.structure.losses")
    if set(losses) != set(_LOSS_NAMES):
        _invalid(f"{field}.aggregate.structure.losses is incomplete")
    loss_batches = _mapping(structure.get("loss_batches"), f"{field}.aggregate.structure.loss_batches")
    if set(loss_batches) != set(_LOSS_NAMES):
        _invalid(f"{field}.aggregate.structure.loss_batches is incomplete")
    for name in _LOSS_NAMES:
        loss = _number(losses.get(name), f"{field}.aggregate.structure.losses.{name}")
        if loss < 0:
            _invalid(f"{field}.aggregate.structure.losses.{name} must be non-negative")
        summary = _validate_rms(loss_batches[name], f"{field}.aggregate.structure.loss_batches.{name}")
        if loss != summary["mean"]:
            _invalid(f"{field}.aggregate.structure.losses.{name} does not match its 64 batches")
    metrics = _mapping(structure.get("metrics"), f"{field}.aggregate.structure.metrics")
    if set(metrics) != set(_METRICS):
        _invalid(f"{field}.aggregate.structure.metrics is incomplete")
    for name in _METRICS:
        _number(metrics.get(name), f"{field}.aggregate.structure.metrics.{name}")
    totals = _mapping(structure.get("totals"), f"{field}.aggregate.structure.totals")
    if set(totals) != set(_METRIC_TOTALS):
        _invalid(f"{field}.aggregate.structure.totals is incomplete")
    numeric_totals = {name: _number(totals[name], f"{field}.aggregate.structure.totals.{name}") for name in totals}
    recomputed_metrics = _metrics_from_totals(numeric_totals, f"{field}.aggregate.structure.totals")
    for name, recomputed in recomputed_metrics.items():
        if metrics[name] != recomputed:
            _invalid(f"{field}.aggregate.structure.metrics.{name} does not match totals")
    rms = _mapping(structure.get("rms"), f"{field}.aggregate.structure.rms")
    rms["residual_rms"] = _validate_rms(rms.get("residual_rms"), f"{field}.aggregate.structure.rms.residual_rms")
    rms["structured_rms"] = _validate_rms(rms.get("structured_rms"), f"{field}.aggregate.structure.rms.structured_rms")
    return document


def _validate_record_header(record: dict[str, Any], expected_type: str, field: str) -> None:
    if record.get("schema") != _evidence.TRAINING_EVIDENCE_SCHEMA or record.get("version") != 2:
        _invalid(f"{field} has an invalid training evidence schema")
    if record.get("record") != expected_type:
        _invalid(f"{field}.record must equal {expected_type!r}")


def _validate_resolved_config(
    run: dict[str, Any], expected_steps: int, evidence_path: str | pathlib.Path, field: str
) -> None:
    resolved = _mapping(run.get("resolved_config"), f"{field}.run.resolved_config")
    if resolved.get("schema") != _evidence.RESOLVED_TRAIN_CONFIG_SCHEMA or resolved.get("version") != 1:
        _invalid(f"{field}.run.resolved_config has an invalid schema")
    value = _mapping(resolved.get("value"), f"{field}.run.resolved_config.value")
    expected_type = f"{_config.TrainConfig.__module__}.{_config.TrainConfig.__qualname__}"
    if value.get("__type__") != expected_type:
        _invalid(f"{field}.run.resolved_config is not a TrainConfig")
    fields = _mapping(value.get("fields"), f"{field}.run.resolved_config.value.fields")
    field_names = {config_field.name for config_field in dataclasses.fields(_config.TrainConfig)}
    if set(fields) != field_names:
        _invalid(f"{field}.run.resolved_config does not record every TrainConfig field")

    digest = _validate_hex(run.get("resolved_config_sha256"), f"{field}.run.resolved_config_sha256", _HEX_64)
    if digest != _evidence.canonical_json_sha256(resolved):
        _invalid(f"{field}.run.resolved_config_sha256 does not match resolved_config")

    actual_evidence_path = str(pathlib.Path(evidence_path).expanduser().resolve())
    if run.get("evidence_path") != actual_evidence_path or fields["evidence_path"] != actual_evidence_path:
        _invalid(f"{field}.run evidence_path does not resolve to its input file")
    for name in _OUTPUT_CONFIG_FIELDS:
        if not isinstance(fields[name], str) or not fields[name]:
            _invalid(f"{field}.run.resolved_config field {name} must be a non-empty string")

    frozen = dataclasses.replace(
        _config.get_config(_CONFIG),
        exp_name=fields["exp_name"],
        checkpoint_base_dir=fields["checkpoint_base_dir"],
        evidence_path=actual_evidence_path,
        seed=42,
        batch_size=8,
        num_workers=0,
        num_train_steps=expected_steps,
        log_interval=1,
        save_interval=expected_steps,
        keep_period=5000,
        overwrite=False,
        resume=False,
        wandb_enabled=False,
        fsdp_devices=1,
    )
    expected_resolved, _ = _evidence.resolved_train_config(frozen)
    if resolved != expected_resolved:
        _invalid(
            f"{field}.run.resolved_config does not match the frozen Stage 1 contract "
            "(workers=0, log=1, save=gate, overwrite/resume/wandb=false, fsdp=1)"
        )
    if run.get("norm_stats_sha256") != _NORM_STATS_SHA256:
        _invalid(f"{field}.run.norm_stats_sha256 does not match the frozen protocol digest")
    if _evidence.config_norm_stats_sha256(frozen) != _NORM_STATS_SHA256:
        _invalid("The configured norm_stats.json content no longer matches the frozen protocol digest")
    if run.get("exp_name") != fields["exp_name"]:
        _invalid(f"{field}.run.exp_name does not match resolved_config")


def _validate_training_evidence(
    records: list[dict[str, Any]],
    expected_steps: int,
    field: str,
    evidence_path: str | pathlib.Path,
) -> dict[str, Any]:
    expected_param_steps = [0, 100] if expected_steps == 100 else [0, 100, expected_steps]
    expected_record_count = 2 + expected_steps + len(expected_param_steps[1:]) + 1
    if len(records) != expected_record_count:
        _invalid(f"{field} must contain exactly {expected_record_count} records")

    cursor = 0
    run = records[cursor]
    _validate_record_header(run, "run", f"{field}[{cursor}]")
    cursor += 1
    if run.get("config") != _CONFIG or run.get("seed") != 42 or run.get("batch_size") != 8:
        _invalid(f"{field} run identity does not match the preregistered Stage 1 config")
    if run.get("log_interval") != 1:
        _invalid(f"{field}.run.log_interval must equal 1 for per-step evidence")
    if run.get("num_train_steps") != expected_steps or run.get("start_step") != 0:
        _invalid(f"{field} run step contract is invalid")
    if not isinstance(run.get("exp_name"), str) or not run["exp_name"]:
        _invalid(f"{field} run exp_name must be non-empty")
    _validate_hex(run.get("git_commit"), f"{field}.git_commit", _HEX_40)
    for name in ("manifest_fingerprint", "evaluation_fingerprint", "index_sha256"):
        _validate_hex(run.get(name), f"{field}.{name}", _HEX_64)
    expected_run_digests = {
        "manifest_fingerprint": _MANIFEST_FINGERPRINT,
        "evaluation_fingerprint": _EVALUATION_FINGERPRINT,
        "index_sha256": _INDEX_SHA256,
    }
    for name, expected_value in expected_run_digests.items():
        if run.get(name) != expected_value:
            _invalid(f"{field}.run.{name} does not match the frozen protocol digest")
    _validate_dirty_provenance(run, f"{field}.run")
    _validate_resolved_config(run, expected_steps, evidence_path, field)

    state0 = records[cursor]
    _validate_record_header(state0, "params", f"{field}[{cursor}]")
    cursor += 1
    if state0.get("state_step") != 0 or state0.get("milestones") != ["state0"]:
        _invalid(f"{field} state0 parameter record is invalid")
    params = {
        0: _validate_fingerprint(state0.get("trainable_params"), f"{field}.params.state0.trainable", scope="trainable")
    }
    frozen_params = {
        0: _validate_fingerprint(state0.get("frozen_params"), f"{field}.params.state0.frozen", scope="frozen")
    }
    full_params = {0: _validate_fingerprint(state0.get("full_params"), f"{field}.params.state0.full", scope="full")}
    _require_fingerprint_value(params[0], _INITIAL_TRAINABLE_FINGERPRINT, f"{field}.params.state0.trainable")
    _require_fingerprint_value(frozen_params[0], _FROZEN_FINGERPRINT, f"{field}.params.state0.frozen")
    _require_fingerprint_value(full_params[0], _INITIAL_FULL_FINGERPRINT, f"{field}.params.state0.full")
    _validate_param_partition(params[0], frozen_params[0], full_params[0], f"{field}.params.state0")

    metrics = []
    for state_step in range(1, expected_steps + 1):
        record = records[cursor]
        _validate_record_header(record, "metrics", f"{field}[{cursor}]")
        cursor += 1
        if record.get("state_step") != state_step or record.get("step") != state_step - 1:
            _invalid(f"{field} metric state steps must be contiguous from 1")
        values = _mapping(record.get("metrics"), f"{field}.metrics[{state_step}]")
        if set(values) != _TRAIN_METRICS:
            _invalid(f"{field}.metrics[{state_step}] does not contain the complete Stage 1 metric set")
        for name, value in values.items():
            _number(value, f"{field}.metrics[{state_step}].{name}")
        metrics.append({"step": record["step"], "state_step": state_step, "metrics": values})

        if state_step in (100, expected_steps):
            record = records[cursor]
            _validate_record_header(record, "params", f"{field}[{cursor}]")
            cursor += 1
            milestones = []
            if state_step == 100:
                milestones.append("state100")
            if state_step == expected_steps:
                milestones.append("final")
            if record.get("state_step") != state_step or record.get("milestones") != milestones:
                _invalid(f"{field} parameter milestones are invalid at state step {state_step}")
            params[state_step] = _validate_fingerprint(
                record.get("trainable_params"), f"{field}.params.state{state_step}.trainable", scope="trainable"
            )
            if "final" in milestones:
                frozen_params[state_step] = _validate_fingerprint(
                    record.get("frozen_params"), f"{field}.params.state{state_step}.frozen", scope="frozen"
                )
                full_params[state_step] = _validate_fingerprint(
                    record.get("full_params"), f"{field}.params.state{state_step}.full", scope="full"
                )
                _require_fingerprint_value(
                    frozen_params[state_step], _FROZEN_FINGERPRINT, f"{field}.params.state{state_step}.frozen"
                )
                _validate_param_partition(
                    params[state_step],
                    frozen_params[state_step],
                    full_params[state_step],
                    f"{field}.params.state{state_step}",
                )

    complete = records[cursor]
    _validate_record_header(complete, "complete", f"{field}[{cursor}]")
    if complete.get("state_step") != expected_steps or complete.get("metric_count") != expected_steps:
        _invalid(f"{field} completion counts are invalid")
    if complete.get("params_state_steps") != expected_param_steps:
        _invalid(f"{field} completion parameter steps are invalid")
    if complete.get("final_trainable_params") != params[expected_steps]:
        _invalid(f"{field} completion fingerprint does not match final parameters")
    if complete.get("final_frozen_params") != frozen_params[expected_steps]:
        _invalid(f"{field} completion frozen fingerprint does not match final parameters")
    if complete.get("final_full_params") != full_params[expected_steps]:
        _invalid(f"{field} completion full fingerprint does not match final parameters")
    for state_step, fingerprint in params.items():
        counts = (fingerprint["leaf_count"], fingerprint["element_count"], fingerprint["byte_count"])
        state0_counts = (params[0]["leaf_count"], params[0]["element_count"], params[0]["byte_count"])
        if counts != state0_counts:
            _invalid(f"{field} trainable parameter shape changed at state step {state_step}")
    return {
        "run": run,
        "params": params,
        "frozen_params": frozen_params,
        "full_params": full_params,
        "metrics": metrics,
    }


def _validate_reference_gate(document: dict[str, Any]) -> dict[str, Any]:
    if document.get("schema") != RESULT_SCHEMA or document.get("version") != 2:
        _invalid("reference_100_gate has an invalid result schema")
    if document.get("gate_step") != 100:
        _invalid("reference_100_gate.gate_step must equal 100")
    if document.get("status") != "PASS" or document.get("promotion_eligible") is not True:
        _invalid("reference_100_gate must be a promotion-eligible PASS")
    if document.get("failed_check_ids") != []:
        _invalid("reference_100_gate PASS cannot contain failed checks")
    checks = document.get("checks")
    if (
        not isinstance(checks, list)
        or not checks
        or any(not isinstance(check, dict) or check.get("passed") is not True for check in checks)
    ):
        _invalid("reference_100_gate checks must all pass")
    if [check.get("name") for check in checks] != list(_STAGE100_CHECK_IDS):
        _invalid("reference_100_gate does not contain the exact Stage 100 check set")

    identity = _mapping(document.get("identity"), "reference_100_gate.identity")
    if identity.get("config") != _CONFIG:
        _invalid("reference_100_gate.identity.config is invalid")
    _validate_hex(identity.get("git_commit"), "reference_100_gate.identity.git_commit", _HEX_40)
    for name in (
        "manifest_fingerprint",
        "evaluation_fingerprint",
        "index_sha256",
        "state0_trainable_sha256",
        "state0_frozen_sha256",
        "state0_full_sha256",
        "candidate_trainable_sha256",
        "candidate_frozen_sha256",
        "candidate_full_sha256",
        "resolved_config_sha256",
        "norm_stats_sha256",
    ):
        _validate_hex(identity.get(name), f"reference_100_gate.identity.{name}", _HEX_64)
    _validate_dirty_provenance(identity, "reference_100_gate.identity")

    evidence_files = _mapping(document.get("evidence_files"), "reference_100_gate.evidence_files")
    for name in ("anchor_eval", "candidate_eval", "training"):
        _validate_hex(evidence_files.get(name), f"reference_100_gate.evidence_files.{name}", _HEX_64)
    return document


def _require_identity(
    anchor: dict[str, Any],
    candidate: dict[str, Any],
    training: dict[str, Any],
    gate_step: int,
    reference: dict[str, Any] | None,
    reference_eval: dict[str, Any] | None,
    reference_gate: dict[str, Any] | None,
    evidence_files: dict[str, str],
) -> None:
    run = training["run"]
    for name in _RUN_IDENTITY:
        if anchor.get(name) != candidate.get(name) or candidate.get(name) != run.get(name):
            _invalid(f"Identity mismatch for {name}")
    anchor_windows = [(window["ordinal"], window["sample_id"]) for window in anchor["windows"]]
    candidate_windows = [(window["ordinal"], window["sample_id"]) for window in candidate["windows"]]
    if anchor_windows != candidate_windows:
        _invalid("Anchor and candidate evaluation window identities differ")
    if anchor["trainable_params"] != training["params"][0]:
        _invalid("Training state0 fingerprint does not match the anchor evaluation")
    if anchor["frozen_params"] != training["frozen_params"][0]:
        _invalid("Training state0 frozen fingerprint does not match the anchor evaluation")
    if anchor["full_params"] != training["full_params"][0]:
        _invalid("Training state0 full fingerprint does not match the anchor evaluation")
    if candidate["trainable_params"] != training["params"][gate_step]:
        _invalid("Training final fingerprint does not match the candidate evaluation")
    if candidate["frozen_params"] != anchor["frozen_params"]:
        _invalid("Candidate frozen parameters differ from the anchor")
    if candidate["frozen_params"] != training["frozen_params"][gate_step]:
        _invalid("Training final frozen fingerprint does not match the candidate evaluation")
    if candidate["full_params"] != training["full_params"][gate_step]:
        _invalid("Training final full fingerprint does not match the candidate evaluation")

    if gate_step == 1000:
        if reference is None or reference_eval is None or reference_gate is None:
            _invalid("The 1000-step gate requires independent 100-step evidence, eval, and a PASS gate result")
        for name in _RUN_IDENTITY:
            if reference["run"].get(name) != run.get(name):
                _invalid(f"100-step reproduction identity mismatch for {name}")
        if reference["run"].get("log_interval") != run.get("log_interval"):
            _invalid("100-step reproduction log_interval differs")
        if reference["params"][0] != training["params"][0]:
            _invalid("The 100-step and 1000-step runs do not share the same state0 fingerprint")
        if reference["frozen_params"][0] != training["frozen_params"][0]:
            _invalid("The 100-step and 1000-step runs do not share the same state0 frozen fingerprint")
        if reference["full_params"][0] != training["full_params"][0]:
            _invalid("The 100-step and 1000-step runs do not share the same state0 full fingerprint")
        for name in _RUN_IDENTITY:
            if reference_eval.get(name) != reference["run"].get(name):
                _invalid(f"Reference 100 evaluation identity mismatch for {name}")
        reference_windows = [(window["ordinal"], window["sample_id"]) for window in reference_eval["windows"]]
        if reference_windows != anchor_windows:
            _invalid("Reference 100 evaluation window identities differ from the anchor")
        if reference_eval["trainable_params"] != reference["params"][100]:
            _invalid("Reference 100 evaluation does not match its training final parameters")
        if reference_eval["frozen_params"] != reference["frozen_params"][100]:
            _invalid("Reference 100 evaluation does not match its training frozen parameters")
        if reference_eval["full_params"] != reference["full_params"][100]:
            _invalid("Reference 100 evaluation does not match its training full parameters")

        reference_identity = reference_gate["identity"]
        expected_reference_identity = {
            "config": candidate["config"],
            "git_commit": candidate["git_commit"],
            "manifest_fingerprint": candidate["manifest_fingerprint"],
            "evaluation_fingerprint": candidate["evaluation_fingerprint"],
            "index_sha256": candidate["index_sha256"],
            "state0_trainable_sha256": training["params"][0]["sha256"],
            "state0_frozen_sha256": training["frozen_params"][0]["sha256"],
            "state0_full_sha256": training["full_params"][0]["sha256"],
            "candidate_trainable_sha256": reference["params"][100]["sha256"],
            "candidate_frozen_sha256": reference["frozen_params"][100]["sha256"],
            "candidate_full_sha256": reference["full_params"][100]["sha256"],
            "resolved_config_sha256": reference["run"]["resolved_config_sha256"],
            "norm_stats_sha256": _NORM_STATS_SHA256,
            "dirty_files": _evidence.ALLOWED_DIRTY_FILES,
            "dirty_file_sha256": _DIRTY_FILE_SHA256,
        }
        for name, expected in expected_reference_identity.items():
            if reference_identity.get(name) != expected:
                _invalid(f"reference_100_gate identity mismatch for {name}")
        if reference_gate["evidence_files"]["anchor_eval"] != evidence_files["anchor_eval"]:
            _invalid("reference_100_gate anchor evidence hash differs")
        if reference_gate["evidence_files"]["training"] != evidence_files["reference_100"]:
            _invalid("reference_100_gate training evidence hash differs")
        if reference_gate["evidence_files"]["candidate_eval"] != evidence_files["reference_100_eval"]:
            _invalid("reference_100_gate candidate evaluation hash differs")
        recomputed_checks = _stage100_checks(anchor, reference_eval, reference)
        if not all(check["passed"] for check in recomputed_checks):
            _invalid("Reference 100 evidence no longer passes the Stage 100 gate")
        if reference_gate["checks"] != recomputed_checks:
            _invalid("reference_100_gate checks do not match recomputed Stage 100 checks")


def _criterion(name: str, observed: Any, operator: str, threshold: Any, *, passed: bool) -> dict[str, Any]:
    return {"name": name, "observed": observed, "operator": operator, "threshold": threshold, "passed": passed}


def _file_sha256(path: str | pathlib.Path) -> str:
    digest = hashlib.sha256()
    try:
        with pathlib.Path(path).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as error:
        raise InvalidEvidenceError(f"Cannot hash evidence file {path}: {error}") from error
    return digest.hexdigest()


def _stage100_checks(
    anchor: dict[str, Any], candidate: dict[str, Any], training: dict[str, Any]
) -> list[dict[str, Any]]:
    anchor_structure = anchor["aggregate"]["structure"]
    structure = candidate["aggregate"]["structure"]
    losses = structure["losses"]
    metrics = structure["metrics"]
    improved = [name for name in _COMPONENT_LOSSES if losses[name] < anchor_structure["losses"][name]]
    worsened = [name for name in _COMPONENT_LOSSES if losses[name] > 1.10 * anchor_structure["losses"][name]]
    grad_norms = [record["metrics"]["grad_norm"] for record in training["metrics"]]
    first_median = float(statistics.median(grad_norms[:20]))
    last_median = float(statistics.median(grad_norms[-20:]))
    last_p95 = float(np.percentile(grad_norms[-20:], 95))
    retrieval_margin = metrics["temporal_retrieval"] - metrics["temporal_retrieval_chance"]
    return [
        _criterion("structural_loss", losses["structural"], "<=", 8.22, passed=losses["structural"] <= 8.22),
        _criterion("component_losses_improved", improved, "count >=", 5, passed=len(improved) >= 5),
        _criterion("component_losses_not_worse_by_over_10pct", worsened, "count ==", 0, passed=not worsened),
        _criterion("mean_giou", metrics["mean_giou"], ">=", 0.0, passed=metrics["mean_giou"] >= 0.0),
        _criterion("box_l1", metrics["box_l1"], "<=", 0.35, passed=metrics["box_l1"] <= 0.35),
        _criterion("mask_dice", metrics["mask_dice"], ">=", 0.15, passed=metrics["mask_dice"] >= 0.15),
        _criterion("objectness_f1", metrics["objectness_f1"], ">=", 0.40, passed=metrics["objectness_f1"] >= 0.40),
        _criterion(
            "top8_relevance_recall",
            metrics["top8_relevance_recall"],
            ">=",
            0.75,
            passed=metrics["top8_relevance_recall"] >= 0.75,
        ),
        _criterion("temporal_retrieval_margin", retrieval_margin, ">=", 0.10, passed=retrieval_margin >= 0.10),
        _criterion(
            "grad_norm_last20_median",
            {"first20": first_median, "last20": last_median},
            "last20 < first20",
            None,
            passed=last_median < first_median,
        ),
        _criterion("grad_norm_last20_p95", last_p95, "<", 50.0, passed=last_p95 < 50.0),
    ]


def _stage1000_checks(
    candidate: dict[str, Any], training: dict[str, Any], reference: dict[str, Any]
) -> list[dict[str, Any]]:
    structure = candidate["aggregate"]["structure"]
    losses = structure["losses"]
    metrics = structure["metrics"]
    structured_batches = structure["rms"]["structured_rms"]["batches"]
    residual_batches = structure["rms"]["residual_rms"]["batches"]
    structured_mean = structure["rms"]["structured_rms"]["mean"]
    residual_max = structure["rms"]["residual_rms"]["max"]
    metric_mismatch_steps = [
        step
        for step, (reference_record, current_record) in enumerate(
            zip(reference["metrics"], training["metrics"][:100], strict=True)
        )
        if reference_record != current_record
    ]
    return [
        _criterion(
            "state100_trainable_reproduction",
            {
                "reference": reference["params"][100]["sha256"],
                "current": training["params"][100]["sha256"],
            },
            "==",
            None,
            passed=reference["params"][100] == training["params"][100],
        ),
        _criterion(
            "first100_raw_metrics_reproduction",
            {
                "mismatch_count": len(metric_mismatch_steps),
                "first_mismatch_step": next(iter(metric_mismatch_steps), None),
            },
            "exact",
            None,
            passed=not metric_mismatch_steps,
        ),
        _criterion("structural_loss", losses["structural"], "<=", 3.0, passed=losses["structural"] <= 3.0),
        _criterion("mean_giou", metrics["mean_giou"], ">", 0.50, passed=metrics["mean_giou"] > 0.50),
        _criterion("box_l1", metrics["box_l1"], "<", 0.10, passed=metrics["box_l1"] < 0.10),
        _criterion("mask_dice", metrics["mask_dice"], ">", 0.60, passed=metrics["mask_dice"] > 0.60),
        _criterion("objectness_f1", metrics["objectness_f1"], ">", 0.80, passed=metrics["objectness_f1"] > 0.80),
        _criterion(
            "top8_relevance_recall",
            metrics["top8_relevance_recall"],
            ">",
            0.95,
            passed=metrics["top8_relevance_recall"] > 0.95,
        ),
        _criterion(
            "temporal_retrieval",
            metrics["temporal_retrieval"],
            ">",
            0.80,
            passed=metrics["temporal_retrieval"] > 0.80,
        ),
        _criterion("id_switch_rate", metrics["id_switch_rate"], "<", 0.10, passed=metrics["id_switch_rate"] < 0.10),
        _criterion(
            "structured_rms_batches",
            {"mean": structured_mean, "min": min(structured_batches), "max": max(structured_batches)},
            "mean in",
            [0.95, 1.05],
            passed=0.95 <= structured_mean <= 1.05,
        ),
        _criterion(
            "residual_rms_batches",
            {"max": residual_max, "count": len(residual_batches)},
            "max ==",
            0.0,
            passed=residual_max == 0.0 and all(value == 0.0 for value in residual_batches),
        ),
    ]


def check_stage1_gate(
    *,
    gate_step: int,
    anchor_eval_path: str | pathlib.Path,
    candidate_eval_path: str | pathlib.Path,
    training_evidence_path: str | pathlib.Path,
    reference_100_evidence_path: str | pathlib.Path | None = None,
    reference_100_eval_path: str | pathlib.Path | None = None,
    reference_100_gate_path: str | pathlib.Path | None = None,
) -> dict[str, Any]:
    if gate_step not in (100, 1000):
        _invalid("gate_step must be 100 or 1000")
    anchor = _validate_eval(_load_json(anchor_eval_path), "anchor_eval", 0)
    candidate = _validate_eval(_load_json(candidate_eval_path), "candidate_eval", gate_step)
    training = _validate_training_evidence(
        _load_jsonl(training_evidence_path), gate_step, "training_evidence", training_evidence_path
    )
    reference = None
    reference_eval = None
    reference_gate = None
    if gate_step == 1000:
        if reference_100_evidence_path is None or reference_100_eval_path is None or reference_100_gate_path is None:
            _invalid(
                "The 1000-step gate requires --reference-100-evidence, --reference-100-eval, and --reference-100-gate"
            )
        reference = _validate_training_evidence(
            _load_jsonl(reference_100_evidence_path),
            100,
            "reference_100_evidence",
            reference_100_evidence_path,
        )
        reference_eval = _validate_eval(_load_json(reference_100_eval_path), "reference_100_eval", 100)
        reference_gate = _validate_reference_gate(_load_json(reference_100_gate_path))
    elif any(
        path is not None for path in (reference_100_evidence_path, reference_100_eval_path, reference_100_gate_path)
    ):
        _invalid("The 100-step gate does not accept 100-step reference inputs")

    evidence_files = {
        "anchor_eval": _file_sha256(anchor_eval_path),
        "candidate_eval": _file_sha256(candidate_eval_path),
        "training": _file_sha256(training_evidence_path),
    }
    if (
        reference_100_evidence_path is not None
        and reference_100_eval_path is not None
        and reference_100_gate_path is not None
    ):
        evidence_files["reference_100"] = _file_sha256(reference_100_evidence_path)
        evidence_files["reference_100_eval"] = _file_sha256(reference_100_eval_path)
        evidence_files["reference_100_gate"] = _file_sha256(reference_100_gate_path)
    _require_identity(
        anchor,
        candidate,
        training,
        gate_step,
        reference,
        reference_eval,
        reference_gate,
        evidence_files,
    )

    checks = (
        _stage100_checks(anchor, candidate, training)
        if gate_step == 100
        else _stage1000_checks(candidate, training, reference)
    )
    status = "PASS" if all(check["passed"] for check in checks) else "FAIL"
    failed_check_ids = [check["name"] for check in checks if not check["passed"]]
    return {
        "schema": RESULT_SCHEMA,
        "version": 2,
        "status": status,
        "promotion_eligible": status == "PASS",
        "gate_step": gate_step,
        "identity": {
            "config": candidate["config"],
            "git_commit": candidate["git_commit"],
            "manifest_fingerprint": candidate["manifest_fingerprint"],
            "evaluation_fingerprint": candidate["evaluation_fingerprint"],
            "index_sha256": candidate["index_sha256"],
            "state0_trainable_sha256": anchor["trainable_params"]["sha256"],
            "state0_frozen_sha256": anchor["frozen_params"]["sha256"],
            "state0_full_sha256": anchor["full_params"]["sha256"],
            "candidate_trainable_sha256": candidate["trainable_params"]["sha256"],
            "candidate_frozen_sha256": candidate["frozen_params"]["sha256"],
            "candidate_full_sha256": candidate["full_params"]["sha256"],
            "dirty_files": candidate["dirty_files"],
            "dirty_file_sha256": candidate["dirty_file_sha256"],
            "resolved_config_sha256": training["run"]["resolved_config_sha256"],
            "norm_stats_sha256": candidate["norm_stats_sha256"],
        },
        "evidence_files": evidence_files,
        "failed_check_ids": failed_check_ids,
        "checks": checks,
    }


def _result(status: str, gate_step: int, error: str) -> dict[str, Any]:
    return {
        "schema": RESULT_SCHEMA,
        "version": 2,
        "status": status,
        "promotion_eligible": False,
        "gate_step": gate_step,
        "identity": None,
        "evidence_files": {},
        "failed_check_ids": [],
        "checks": [],
        "errors": [error],
    }


def _write_result(result: dict[str, Any], output: str | None) -> None:
    serialized = json.dumps(result, allow_nan=False, indent=2, sort_keys=True)
    if output is not None:
        path = pathlib.Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate-step", type=int, choices=(100, 1000), required=True)
    parser.add_argument("--anchor-eval", required=True)
    parser.add_argument("--candidate-eval", required=True)
    parser.add_argument("--training-evidence", required=True)
    parser.add_argument("--reference-100-evidence")
    parser.add_argument("--reference-100-eval")
    parser.add_argument("--reference-100-gate")
    parser.add_argument("--output")
    args = parser.parse_args(argv)

    try:
        result = check_stage1_gate(
            gate_step=args.gate_step,
            anchor_eval_path=args.anchor_eval,
            candidate_eval_path=args.candidate_eval,
            training_evidence_path=args.training_evidence,
            reference_100_evidence_path=args.reference_100_evidence,
            reference_100_eval_path=args.reference_100_eval,
            reference_100_gate_path=args.reference_100_gate,
        )
    except InvalidEvidenceError as error:
        result = _result("INVALID", args.gate_step, str(error))
        exit_code = EXIT_INVALID
    except Exception as error:
        result = _result("ERROR", args.gate_step, f"{type(error).__name__}: {error}")
        exit_code = EXIT_INTERNAL
    else:
        exit_code = EXIT_PASS if result["status"] == "PASS" else EXIT_FAIL
    _write_result(result, args.output)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
