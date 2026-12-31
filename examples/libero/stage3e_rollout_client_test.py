"""Focused tests for the optional Stage 3E replay diagnostics."""

from __future__ import annotations

import importlib.util
import json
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


def test_rollout_protocol_records_explicit_n6_without_changing_n5_default() -> None:
    protocol = _CLIENT.rollout_protocol(6, initial_states_per_task=50)

    assert protocol["replan_steps"] == 6
    assert protocol["initial_states_per_task"] == 50
    assert _CLIENT.FROZEN_PROTOCOL["replan_steps"] == 5
    assert _CLIENT.FROZEN_PROTOCOL["initial_states_per_task"] == 10
    with pytest.raises(ValueError, match="Unsupported replan steps"):
        _CLIENT.rollout_protocol(4)
    with pytest.raises(ValueError, match="Unsupported initial states per task"):
        _CLIENT.rollout_protocol(6, initial_states_per_task=51)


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


def test_trace_write_is_atomic_and_never_rewrites_an_invocation(tmp_path: Path) -> None:
    path = tmp_path / "trace.jsonl"
    records = [{"query_index": 0, "value": [1, 2]}, {"query_index": 1, "value": [3, 4]}]
    assert _CLIENT._write_trace_best_effort(path, records)
    assert [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] == records
    assert not _CLIENT._write_trace_best_effort(path, [{"query_index": 2}])
    assert [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] == records


def test_block_summary_path_separates_task_ranges_and_preserves_full_suite_name(tmp_path: Path) -> None:
    args = SimpleNamespace(output_dir=tmp_path, initial_state_start=0, initial_state_stop=50, task_start=6, task_stop=7)
    assert _CLIENT.block_summary_path(args) == tmp_path / "tasks_06_07_block_00_50_summary.json"
    args.task_start, args.task_stop = 7, 8
    assert _CLIENT.block_summary_path(args) == tmp_path / "tasks_07_08_block_00_50_summary.json"
    args.task_start, args.task_stop = 0, 10
    args.initial_state_stop = 10
    assert _CLIENT.block_summary_path(args) == tmp_path / "block_00_10_summary.json"


def test_trace_path_is_opt_in_and_case_scoped(tmp_path: Path) -> None:
    disabled = SimpleNamespace(trace_dir=None, suite="libero_goal")
    assert _CLIENT._trace_path(disabled, 2, 7, "run") is None
    enabled = SimpleNamespace(trace_dir=tmp_path, suite="libero_goal")
    assert _CLIENT._trace_path(enabled, 2, 7, "run") == (
        tmp_path / "libero_goal" / "task_02" / "initial_07" / "run.jsonl"
    )


def test_json_safe_is_deterministic_and_bounded() -> None:
    payload = {"z": list(range(100)), "a": "x" * 3000}
    first = _CLIENT._json_safe(payload)
    assert first == _CLIENT._json_safe(payload)
    assert len(first["z"]) == _CLIENT.TRACE_MAX_ITEMS + 1
    assert first["a"]["truncated_char_count"] == 3000 - _CLIENT.TRACE_MAX_TEXT


class _FakeTask:
    problem_folder = "folder"
    bddl_file = "task.bddl"
    language = "fake task"


class _FakeSuite:
    def get_task(self, _task_id):
        return _FakeTask()

    def get_task_init_states(self, _task_id):
        return [np.asarray([1, 2, 3], dtype=np.int64)]


class _FakeEnv:
    def __init__(self, **_kwargs):
        self.actions = []
        self.obs = {
            "agentview_image": np.zeros((256, 256, 3), dtype=np.uint8),
            "robot0_eye_in_hand_image": np.ones((256, 256, 3), dtype=np.uint8),
            "robot0_eef_pos": np.zeros(3, dtype=np.float32),
            "robot0_eef_quat": np.asarray([0, 0, 0, 1], dtype=np.float32),
            "robot0_gripper_qpos": np.zeros(2, dtype=np.float32),
        }

    def seed(self, _seed):
        pass

    def reset(self):
        pass

    def set_init_state(self, _initial_state):
        return self.obs

    def step(self, action):
        self.actions.append(action)
        return self.obs, 0.25, bool(action[0]), {"extra": "x" * 3000}

    def close(self):
        pass


class _TenStepEnv(_FakeEnv):
    def step(self, action):
        self.actions.append(action)
        return self.obs, 0.25, len(self.actions) == 20, {"extra": "x" * 3000}


class _TwelveStepEnv(_FakeEnv):
    def step(self, action):
        self.actions.append(action)
        return self.obs, 0.25, len(self.actions) == 22, {"extra": "x" * 3000}


class _FakeClient:
    def __init__(self):
        self.executed = []

    def start_episode(self, _episode_id):
        pass

    def observe(self, **_kwargs):
        pass

    def infer(self, element):
        rollout_key = element["rollout_key"]
        return {
            "actions": np.ones((5, 7), dtype=np.float32),
            "matched_rollout_key": rollout_key,
            "matched_noise_sha256": _CLIENT.expected_noise_sha256(rollout_key),
            "matched_noise_protocol": _CLIENT.NOISE_PROTOCOL,
        }

    def record_executed_action(self, action):
        self.executed.append(action.copy())


class _FakeObjectProgressClient(_FakeClient):
    def __init__(self):
        super().__init__()
        self.requests = []

    def infer(self, element):
        request_index = len(self.requests)
        decode_action = element["decode_action"]
        self.requests.append(decode_action)
        result = {
            "object_progress_state": {
                "episode_id": "libero_spatial/0/0",
                "request_index": request_index,
            },
            "object_progress_summary": {
                "phase": {"argmax": 0, "label": "approach", "confidence": 1.0},
                "role": {"assignments": []},
                "slots": {"active_count": 0, "active_indices": []},
            },
        }
        if decode_action:
            rollout_key = element["rollout_key"]
            result.update(
                actions=np.zeros((10, 7), dtype=np.float32),
                matched_rollout_key=rollout_key,
                matched_noise_sha256=_CLIENT.expected_noise_sha256(rollout_key),
                matched_noise_protocol=_CLIENT.NOISE_PROTOCOL,
            )
        return result


def _run_args(trace_dir):
    return SimpleNamespace(
        seed=7,
        suite="libero_spatial",
        condition="test",
        client_mode=_CLIENT.stage3e_client.WEBSOCKET_CLIENT_MODE,
        horizontal_flip_input=False,
        replan_steps=5,
        wait_steps=10,
        protocol=_CLIENT.rollout_protocol(5),
        deployment_identity={"manifest_sha256": "a" * 64},
        trace_dir=trace_dir,
    )


def test_object_progress_advances_every_frame_and_decodes_once_per_five_steps(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(_CLIENT, "OffScreenRenderEnv", _TenStepEnv)
    monkeypatch.setattr(_CLIENT, "get_libero_path", lambda _name: tmp_path)
    args = _run_args(None)
    args.client_mode = _CLIENT.stage3e_client.OBJECT_PROGRESS_CLIENT_MODE
    client = _FakeObjectProgressClient()

    report = _CLIENT.run_episode(args, client, _FakeSuite(), 0, 0)

    assert report["queries"] == 2
    assert report["executed_policy_steps"] == 10
    assert client.requests == [True, False, False, False, False, True, False, False, False, False]
    assert len(client.executed) == 10


def test_object_progress_n6_decodes_once_per_six_steps(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(_CLIENT, "OffScreenRenderEnv", _TwelveStepEnv)
    monkeypatch.setattr(_CLIENT, "get_libero_path", lambda _name: tmp_path)
    args = _run_args(None)
    args.client_mode = _CLIENT.stage3e_client.OBJECT_PROGRESS_CLIENT_MODE
    args.replan_steps = 6
    args.protocol = _CLIENT.rollout_protocol(6)
    client = _FakeObjectProgressClient()

    report = _CLIENT.run_episode(args, client, _FakeSuite(), 0, 0)

    assert report["queries"] == 2
    assert report["executed_policy_steps"] == 12
    assert report["replan_steps"] == 6
    assert report["protocol"]["replan_steps"] == 6
    assert client.requests == [True, False, False, False, False, False] * 2
    assert len(client.executed) == 12


def test_trace_write_failure_and_trace_disabled_mode_leave_rollout_report_unchanged(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(_CLIENT, "OffScreenRenderEnv", _FakeEnv)
    monkeypatch.setattr(_CLIENT, "get_libero_path", lambda _name: tmp_path)
    attempted_paths = []

    def fail_trace(path, _records):
        attempted_paths.append(path)
        return False

    monkeypatch.setattr(_CLIENT, "_write_trace_best_effort", fail_trace)
    disabled_client = _FakeClient()
    disabled_report = _CLIENT.run_episode(_run_args(None), disabled_client, _FakeSuite(), 0, 0)
    assert attempted_paths == []

    enabled_client = _FakeClient()
    failed_trace_report = _CLIENT.run_episode(_run_args(tmp_path), enabled_client, _FakeSuite(), 0, 0)

    assert failed_trace_report == disabled_report
    assert len(attempted_paths) == 1
    assert len(disabled_client.executed) == len(enabled_client.executed) == 1
    np.testing.assert_array_equal(disabled_client.executed[0], enabled_client.executed[0])
