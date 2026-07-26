"""Focused tests for the optional Stage 3E replay diagnostics."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


pytest.importorskip("libero")
pytest.importorskip("openpi_client")

_SCRIPT = Path(__file__).with_name("stage3e_rollout_client.py")
_SPEC = importlib.util.spec_from_file_location("stage3e_rollout_client", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_CLIENT = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_CLIENT)


def test_array_digest_is_content_addressed_and_includes_layout() -> None:
    value = np.arange(6, dtype=np.float32).reshape(2, 3)
    digest = _CLIENT._array_digest(value)
    assert digest["shape"] == [2, 3]
    assert digest["dtype"] == "float32"
    assert digest["sha256"] == _CLIENT._array_digest(value.copy())["sha256"]
    assert digest["sha256"] != _CLIENT._array_digest(value.astype(np.float64))["sha256"]


def test_progress_summary_reports_phase_roles_and_active_slots() -> None:
    result = {
        "object_progress_state": {"episode_id": "episode", "request_index": 3},
        "progress_phase_probabilities": np.asarray([0.1, 0.2, 0.6, 0.1], dtype=np.float32),
        "progress_role_probabilities": np.asarray(
            [[0.1, 0.7, 0.2], [0.8, 0.1, 0.1], [0.2, 0.1, 0.7]], dtype=np.float32
        ),
        "progress_slot_mask": np.asarray([True, False], dtype=np.bool_),
        "progress_visual_slots": np.zeros((2, 4), dtype=np.float32),
        "progress_geometry": np.zeros((2, 5), dtype=np.float32),
    }
    summary = _CLIENT._progress_summary(result)
    assert summary["state"]["request_index"] == 3
    assert summary["phase"]["label"] == "manipulate"
    assert [item["slot"] for item in summary["role"]["assignments"]] == [1, 0, 2]
    assert summary["slots"]["active_count"] == 1
    assert summary["slots"]["active_indices"] == [0]


def test_progress_summary_preserves_bounded_server_summary() -> None:
    summary = _CLIENT._progress_summary(
        {
            "object_progress_state": {"episode_id": "episode", "request_index": 1},
            "object_progress_summary": {
                "phase": {"argmax": 1, "label": "engage", "confidence": 0.75},
                "role": {"assignments": [{"role": "primary", "slot": 0, "confidence": 0.9}]},
                "slots": {"active_count": 1, "active_indices": [0]},
            },
        }
    )
    assert summary["phase"]["label"] == "engage"
    assert summary["role"]["assignments"][0]["slot"] == 0
    assert summary["slots"]["active_indices"] == [0]


def test_append_trace_is_jsonl_and_never_rewrites_previous_events(tmp_path: Path) -> None:
    path = tmp_path / "trace.jsonl"
    _CLIENT._append_trace(path, {"query_index": 0, "value": [1, 2]})
    _CLIENT._append_trace(path, {"query_index": 1, "value": [3, 4]})
    assert path.read_text(encoding="utf-8").splitlines() == [
        '{"query_index":0,"value":[1,2]}',
        '{"query_index":1,"value":[3,4]}',
    ]


def test_trace_path_is_opt_in_and_case_scoped(tmp_path: Path) -> None:
    disabled = SimpleNamespace(trace_dir=None, suite="libero_goal")
    assert _CLIENT._trace_path(disabled, 2, 7) is None
    enabled = SimpleNamespace(trace_dir=tmp_path, suite="libero_goal")
    assert _CLIENT._trace_path(enabled, 2, 7) == tmp_path / "libero_goal" / "task_02" / "initial_07.jsonl"
