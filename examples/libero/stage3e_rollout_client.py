"""Run a resumable matched LIBERO rollout block for one condition and suite."""

from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
import math
from pathlib import Path
from typing import Any
import uuid

from libero.libero import benchmark
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
import numpy as np
from openpi_client import deployment_provenance
from openpi_client import stage3e_client
from openpi_client import websocket_client_policy

DUMMY_ACTION = [0.0] * 6 + [-1.0]
MAX_POLICY_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}
NOISE_PROTOCOL = deployment_provenance.MATCHED_NOISE_PROTOCOL
# N=8 is retained for the chunk-size sensitivity experiment; formal runs use N=6.
SUPPORTED_REPLAN_STEPS = (5, 6, 8)
SUPPORTED_ACTION_HORIZONS = (10, 12)


def rollout_protocol(
    replan_steps: int,
    *,
    action_horizon: int = 10,
    initial_states_per_task: int = 10,
) -> dict[str, Any]:
    if replan_steps not in SUPPORTED_REPLAN_STEPS:
        raise ValueError(f"Unsupported replan steps: {replan_steps}")
    if action_horizon not in SUPPORTED_ACTION_HORIZONS:
        raise ValueError(f"Unsupported action horizon: {action_horizon}")
    if replan_steps > action_horizon:
        raise ValueError("replan_steps cannot exceed action_horizon")
    if not 1 <= initial_states_per_task <= 50:
        raise ValueError(f"Unsupported initial states per task: {initial_states_per_task}")
    return {
        "action_horizon": action_horizon,
        "horizontal_flip_input": False,
        "initial_states_per_task": initial_states_per_task,
        "max_policy_steps": MAX_POLICY_STEPS,
        "noise_protocol": NOISE_PROTOCOL,
        "replan_steps": replan_steps,
        "seed": 7,
        "suites": list(MAX_POLICY_STEPS),
        "tasks_per_suite": 10,
        "wait_steps": 10,
    }


FROZEN_PROTOCOL = rollout_protocol(5)
REPLAY_TRACE_SCHEMA = "stage3e_replay_trace_v1"
PROGRESS_PHASE_NAMES = ("approach", "engage", "manipulate", "complete")
PROGRESS_ROLE_NAMES = ("primary", "goal", "fixture")
TRACE_MAX_DEPTH = 8
TRACE_MAX_ITEMS = 64
TRACE_MAX_TEXT = 2048


def axis_angle(quat):
    quat = quat.copy()
    quat[3] = np.clip(quat[3], -1, 1)
    denominator = np.sqrt(1 - quat[3] * quat[3])
    if math.isclose(denominator, 0):
        return np.zeros(3)
    return quat[:3] * 2 * math.acos(quat[3]) / denominator


def state_from_obs(obs):
    return np.concatenate(
        (obs["robot0_eef_pos"], axis_angle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
    )


def expected_noise_sha256(rollout_key: str, action_horizon: int) -> str:
    digest = hashlib.sha256(f"{NOISE_PROTOCOL}|{rollout_key}".encode()).digest()
    seed = int.from_bytes(digest[:8], "little")
    noise = np.random.default_rng(seed).standard_normal((action_horizon, 32), dtype=np.float32)
    return hashlib.sha256(noise.tobytes()).hexdigest()


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _array_digest(value: Any) -> dict[str, Any]:
    """Return a reproducible, bounded content address for an array."""

    array = np.asarray(value)
    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    dtype = str(contiguous.dtype).encode("utf-8")
    shape = json.dumps(list(contiguous.shape), separators=(",", ":")).encode("ascii")
    digest.update(len(dtype).to_bytes(4, "big"))
    digest.update(dtype)
    digest.update(len(shape).to_bytes(4, "big"))
    digest.update(shape)
    digest.update(contiguous.tobytes(order="C"))
    return {
        "dtype": str(contiguous.dtype),
        "shape": list(contiguous.shape),
        "sha256": digest.hexdigest(),
    }


def _json_safe(value: Any, *, depth: int = 0) -> Any:
    """Convert environment metadata to deterministic JSON without large payloads."""

    if depth >= TRACE_MAX_DEPTH:
        return {"truncated_depth_type": type(value).__name__}
    if isinstance(value, np.ndarray):
        return _array_digest(value)
    if isinstance(value, np.generic):
        return _json_safe(value.item(), depth=depth + 1)
    if isinstance(value, dict):
        keys = sorted(value, key=str)
        safe = {str(key): _json_safe(value[key], depth=depth + 1) for key in keys[:TRACE_MAX_ITEMS]}
        if len(keys) > TRACE_MAX_ITEMS:
            safe["truncated_key_count"] = len(keys) - TRACE_MAX_ITEMS
        return safe
    if isinstance(value, (list, tuple)):
        safe = [_json_safe(item, depth=depth + 1) for item in value[:TRACE_MAX_ITEMS]]
        if len(value) > TRACE_MAX_ITEMS:
            safe.append({"truncated_item_count": len(value) - TRACE_MAX_ITEMS})
        return safe
    if isinstance(value, str):
        if len(value) <= TRACE_MAX_TEXT:
            return value
        return {"text_prefix": value[:TRACE_MAX_TEXT], "truncated_char_count": len(value) - TRACE_MAX_TEXT}
    if value is None or isinstance(value, (int, bool)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    try:
        representation = repr(value)
    except Exception:
        return {"unrepresentable_type": type(value).__name__}
    if len(representation) <= TRACE_MAX_TEXT:
        return representation
    return {"repr_prefix": representation[:TRACE_MAX_TEXT], "truncated_char_count": len(representation) - TRACE_MAX_TEXT}


def _progress_summary(result: dict[str, Any]) -> dict[str, Any]:
    """Summarize server-side ObjectProgress outputs without affecting inference."""

    summary: dict[str, Any] = {"state": _json_safe(result.get("object_progress_state"))}
    server_summary = result.get("object_progress_summary")
    if isinstance(server_summary, dict):
        summary.update(
            {
                name: _json_safe(server_summary.get(name))
                for name in ("phase", "role", "slots")
            }
        )
        if all(
            name not in result
            for name in (
                "progress_phase_probabilities",
                "progress_role_probabilities",
                "progress_slot_mask",
            )
        ):
            return summary
    phase = result.get("progress_phase_probabilities")
    if phase is not None:
        phase_array = np.asarray(phase)
        phase_index = int(np.argmax(phase_array))
        summary["phase"] = {
            "argmax": phase_index,
            "label": PROGRESS_PHASE_NAMES[phase_index]
            if 0 <= phase_index < len(PROGRESS_PHASE_NAMES)
            else None,
            "confidence": float(phase_array[phase_index]),
            "probabilities": phase_array.astype(np.float32).tolist(),
            "content": _array_digest(phase_array),
        }
    else:
        summary["phase"] = None
    roles = result.get("progress_role_probabilities")
    if roles is not None:
        role_array = np.asarray(roles)
        role_rows = []
        for role_index, row in enumerate(role_array):
            slot = int(np.argmax(row))
            role_rows.append(
                {
                    "role": PROGRESS_ROLE_NAMES[role_index]
                    if role_index < len(PROGRESS_ROLE_NAMES)
                    else str(role_index),
                    "slot": slot,
                    "confidence": float(row[slot]),
                }
            )
        summary["role"] = {"assignments": role_rows, "content": _array_digest(role_array)}
    else:
        summary["role"] = None
    slot_mask = result.get("progress_slot_mask")
    if slot_mask is not None:
        mask = np.asarray(slot_mask, dtype=np.bool_)
        summary["slots"] = {
            "active_count": int(mask.sum()),
            "active_indices": np.flatnonzero(mask).astype(np.int64).tolist(),
            "mask": _array_digest(mask),
            "visual_content": _array_digest(result["progress_visual_slots"])
            if result.get("progress_visual_slots") is not None
            else None,
            "geometry_content": _array_digest(result["progress_geometry"])
            if result.get("progress_geometry") is not None
            else None,
        }
    else:
        summary["slots"] = None
    return summary


def _write_trace_best_effort(path: Path, records: list[dict[str, Any]]) -> bool:
    """Atomically publish one unique JSONL trace without affecting evaluation on failure."""

    temporary: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            return False
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        payload = "\n".join(
            json.dumps(record, sort_keys=True, separators=(",", ":")) for record in records
        ) + "\n"
        temporary.write_text(payload, encoding="utf-8")
        temporary.replace(path)
        return True
    except Exception:  # Diagnostic output must never alter rollout semantics.
        return False
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


def block_summary_path(args) -> Path:
    name = f"block_{args.initial_state_start:02d}_{args.initial_state_stop:02d}_summary.json"
    # The 400-case audit reserves block_*_summary.json for full task ranges.
    if (args.task_start, args.task_stop) != (0, 10):
        name = f"tasks_{args.task_start:02d}_{args.task_stop:02d}_{name}"
    return args.output_dir / name


def _trace_path(args, task_id: int, initial_state_index: int, invocation_id: str) -> Path | None:
    trace_dir = getattr(args, "trace_dir", None)
    if trace_dir is None:
        return None
    return (
        trace_dir
        / args.suite
        / f"task_{task_id:02d}"
        / f"initial_{initial_state_index:02d}"
        / f"{invocation_id}.jsonl"
    )


def run_episode(args, client, suite, task_id: int, initial_state_index: int) -> dict:
    task = suite.get_task(task_id)
    initial_state = suite.get_task_init_states(task_id)[initial_state_index]
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
    env.seed(args.seed)
    env.reset()
    obs = env.set_init_state(initial_state)
    base_history = deque(maxlen=8)
    wrist_history = deque(maxlen=8)
    state_history = deque(maxlen=8)
    action_plan = deque()
    action_digest = hashlib.sha256()
    initial_state_sha256 = hashlib.sha256(np.asarray(initial_state).tobytes()).hexdigest()
    noise_hashes = []
    queries = 0
    executed = 0
    done = False
    error = None
    trace_invocation_id = None
    trace_path = None
    if getattr(args, "trace_dir", None) is not None:
        try:
            trace_invocation_id = uuid.uuid4().hex
            trace_path = _trace_path(args, task_id, initial_state_index, trace_invocation_id)
        except Exception:
            trace_invocation_id = None
            trace_path = None
    trace_records: list[dict[str, Any]] = []
    pending_trace: dict[str, Any] | None = None
    try:
        episode_id = f"{args.suite}/{task_id}/{initial_state_index}"
        client.start_episode(episode_id)
        for _ in range(args.wait_steps):
            obs, _, done, _ = env.step(DUMMY_ACTION)
        while executed < MAX_POLICY_STEPS[args.suite] and not done:
            base = obs["agentview_image"][::-1, ::-1]
            wrist = obs["robot0_eye_in_hand_image"][::-1, ::-1]
            if args.horizontal_flip_input:
                base = base[:, ::-1]
                wrist = wrist[:, ::-1]
            base = np.ascontiguousarray(base, dtype=np.uint8)
            wrist = np.ascontiguousarray(wrist, dtype=np.uint8)
            state = state_from_obs(obs).astype(np.float32)
            client.observe(base=base, wrist=wrist, state=state)
            base_history.append(base)
            wrist_history.append(wrist)
            state_history.append(state)
            while len(base_history) < 8:
                base_history.appendleft(base)
                wrist_history.appendleft(wrist)
                state_history.appendleft(state)
            decode_action = not action_plan
            if args.client_mode in stage3e_client.OBJECT_PROGRESS_CLIENT_MODES:
                element = {
                    "observation/image": base,
                    "observation/wrist_image": wrist,
                    "observation/state": state,
                    "prompt": str(task.language),
                    "decode_action": decode_action,
                }
                rollout_key = None
                if decode_action:
                    rollout_key = f"{args.suite}/{task_id}/{initial_state_index}/{queries}"
                    element["rollout_key"] = rollout_key
                result = client.infer(element)
                expected_state = {"episode_id": episode_id, "request_index": executed}
                if result.get("object_progress_state") != expected_state:
                    raise ValueError("Server returned a different object-progress episode/request state")
                if not decode_action and ("actions" in result or "matched_rollout_key" in result):
                    raise ValueError("Object-progress advance returned an action or matched rollout proof")
            if decode_action and args.client_mode not in stage3e_client.OBJECT_PROGRESS_CLIENT_MODES:
                rollout_key = f"{args.suite}/{task_id}/{initial_state_index}/{queries}"
                element = {
                    "observation/image": base,
                    "observation/wrist_image": wrist,
                    "observation/state": state,
                    "prompt": str(task.language),
                    "rollout_key": rollout_key,
                }
                if args.client_mode == stage3e_client.WEBSOCKET_CLIENT_MODE:
                    element["por_history"] = {
                        "base": np.stack(base_history),
                        "wrist": np.stack(wrist_history),
                        "state": np.stack(state_history),
                    }
                result = client.infer(element)
            if decode_action:
                if result.get("matched_rollout_key") != rollout_key:
                    raise ValueError("Server returned a different matched rollout key")
                expected_noise = expected_noise_sha256(rollout_key, args.action_horizon)
                if result.get("matched_noise_sha256") != expected_noise:
                    raise ValueError("Server returned a different matched noise SHA")
                if result.get("matched_noise_protocol") != NOISE_PROTOCOL:
                    raise ValueError("Server returned a different matched noise protocol")
                noise_hashes.append(expected_noise)
                chunk = np.asarray(result["actions"], dtype=np.float64)
                if chunk.shape != (args.action_horizon, 7) or not np.isfinite(chunk).all():
                    raise ValueError(f"Invalid action chunk: {chunk.shape}")
                planned_actions = chunk[: args.replan_steps].copy()
                action_plan.extend(planned_actions)
                if trace_path is not None:
                    try:
                        pending_trace = {
                            "schema": REPLAY_TRACE_SCHEMA,
                            "record_type": "replan",
                            "trace_invocation_id": trace_invocation_id,
                            "case": {
                                "condition": args.condition,
                                "suite": args.suite,
                                "task_id": task_id,
                                "initial_state_index": initial_state_index,
                                "episode_id": episode_id,
                            },
                            "deployment": _json_safe(args.deployment_identity),
                            "initial_state_sha256": initial_state_sha256,
                            "env_seed": args.seed,
                            "query_index": queries,
                            "rollout_key": rollout_key,
                            "matched_noise_sha256": expected_noise,
                            "executed_step_start": executed,
                            "action_horizon": args.action_horizon,
                            "replan_steps": args.replan_steps,
                            "observation": {
                                "base": _array_digest(base),
                                "wrist": _array_digest(wrist),
                                "state": _array_digest(state),
                            },
                            "planned_actions": planned_actions.tolist(),
                            "executed_actions": [],
                            "environment_steps": [],
                            "object_progress": _progress_summary(result),
                        }
                    except Exception:
                        pending_trace = None
                queries += 1
            action = np.asarray(action_plan.popleft(), dtype=np.float64)
            action_digest.update(action.tobytes())
            obs, reward, done, info = env.step(action.tolist())
            if pending_trace is not None:
                try:
                    pending_trace["executed_actions"].append(action.tolist())
                    pending_trace["environment_steps"].append(
                        {
                            "executed_step": executed,
                            "reward": _json_safe(reward),
                            "done": bool(done),
                            "info": _json_safe(info),
                        }
                    )
                except Exception:
                    pending_trace = None
            client.record_executed_action(action.astype(np.float32))
            executed += 1
            if pending_trace is not None and (not action_plan or done):
                pending_trace["executed_step_stop"] = executed
                pending_trace["terminal_done"] = bool(done)
                trace_records.append(pending_trace)
                pending_trace = None
    except Exception as exc:
        error = repr(exc)
    finally:
        if pending_trace is not None and trace_path is not None:
            pending_trace["executed_step_stop"] = executed
            pending_trace["terminal_done"] = bool(done)
            pending_trace["error"] = error or "episode_finalized_before_replan_trace_completed"
            trace_records.append(pending_trace)
        env.close()
    report = {
        "status": "PASS" if error is None and queries > 0 else "FAIL",
        "condition": args.condition,
        "client_mode": args.client_mode,
        "suite": args.suite,
        "task_id": task_id,
        "task_description": str(task.language),
        "initial_state_index": initial_state_index,
        "initial_state_sha256": initial_state_sha256,
        "env_seed": args.seed,
        "wait_steps": args.wait_steps,
        "max_policy_steps": MAX_POLICY_STEPS[args.suite],
        "action_horizon": args.action_horizon,
        "replan_steps": args.replan_steps,
        "horizontal_flip_input": args.horizontal_flip_input,
        "queries": queries,
        "executed_policy_steps": executed,
        "success": bool(done),
        "action_sequence_sha256": action_digest.hexdigest(),
        "noise_protocol": NOISE_PROTOCOL,
        "noise_sha256_by_query": noise_hashes,
        "deployment": args.deployment_identity,
        "protocol": args.protocol,
        "error": error,
    }
    trace_written = False
    if trace_path is not None:
        try:
            trace_written = _write_trace_best_effort(
                trace_path,
                [
                    {
                        "schema": REPLAY_TRACE_SCHEMA,
                        "record_type": "invocation",
                        "trace_invocation_id": trace_invocation_id,
                        "case": {
                            "condition": args.condition,
                            "suite": args.suite,
                            "task_id": task_id,
                            "initial_state_index": initial_state_index,
                        },
                        "deployment": _json_safe(args.deployment_identity),
                        "initial_state_sha256": initial_state_sha256,
                        "env_seed": args.seed,
                        "action_horizon": args.action_horizon,
                        "noise_protocol": NOISE_PROTOCOL,
                    },
                    *trace_records,
                    {
                        "schema": REPLAY_TRACE_SCHEMA,
                        "record_type": "completion",
                        "trace_invocation_id": trace_invocation_id,
                        "status": report["status"],
                        "queries": queries,
                        "action_horizon": args.action_horizon,
                        "executed_policy_steps": executed,
                        "success": bool(done),
                        "noise_sha256_by_query": noise_hashes,
                    },
                ],
            )
        except Exception:
            trace_written = False
    if trace_written:
        report["replay_trace"] = {
            "schema": REPLAY_TRACE_SCHEMA,
            "path": str(trace_path),
            "append_only": True,
            "trace_invocation_id": trace_invocation_id,
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--deployment-manifest", type=Path)
    parser.add_argument(
        "--client-mode",
        choices=stage3e_client.CLIENT_MODES,
        default=stage3e_client.WEBSOCKET_CLIENT_MODE,
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--suite", choices=tuple(MAX_POLICY_STEPS), required=True)
    parser.add_argument("--task-start", type=int, default=0)
    parser.add_argument("--task-stop", type=int, default=10)
    parser.add_argument("--initial-state-start", type=int, required=True)
    parser.add_argument("--initial-state-stop", type=int, required=True)
    parser.add_argument(
        "--trace-dir",
        type=Path,
        help="Optional append-only per-case replay-trace root; omitted by default.",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--wait-steps", type=int, default=10)
    parser.add_argument("--action-horizon", type=int, choices=SUPPORTED_ACTION_HORIZONS, default=10)
    parser.add_argument("--replan-steps", type=int, choices=SUPPORTED_REPLAN_STEPS, default=5)
    parser.add_argument("--horizontal-flip-input", action="store_true")
    args = parser.parse_args()
    if not (0 <= args.initial_state_start < args.initial_state_stop <= 50):
        raise ValueError("Initial-state range must be a non-empty subset of [0, 50)")
    if not (0 <= args.task_start < args.task_stop <= 10):
        raise ValueError("Task range must be a non-empty subset of [0, 10)")
    if args.wait_steps != 10 or args.seed != 7:
        raise ValueError("Stage 3E seed and wait steps are frozen")
    args.protocol = rollout_protocol(
        args.replan_steps,
        action_horizon=args.action_horizon,
        initial_states_per_task=args.initial_state_stop - args.initial_state_start,
    )
    if args.client_mode in stage3e_client.OBJECT_PROGRESS_CLIENT_MODES and args.horizontal_flip_input:
        raise ValueError("object_progress_online_v2 requires canonical unflipped client images")
    if args.client_mode == stage3e_client.OBJECT_PROGRESS_CLIENT_MODE and args.deployment_manifest is None:
        raise ValueError("object_progress_online_v2 requires --deployment-manifest")

    suite = benchmark.get_benchmark_dict()[args.suite]()
    transport = websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    if args.deployment_manifest is not None:
        args.deployment_identity = deployment_provenance.deployment_identity(args.deployment_manifest)
        deployment_provenance.validate_server_metadata(transport.get_server_metadata(), args.deployment_identity)
    else:
        args.deployment_identity = None
    client = stage3e_client.Stage3eClientPolicy(
        transport,
        mode=args.client_mode,
    )
    reports = []
    if suite.n_tasks != 10:
        raise ValueError(f"Stage 3E expects 10 tasks per suite, got {suite.n_tasks}")
    for task_id in range(args.task_start, args.task_stop):
        for initial_state_index in range(args.initial_state_start, args.initial_state_stop):
            path = args.output_dir / f"task_{task_id:02d}" / f"initial_{initial_state_index:02d}.json"
            if path.exists():
                report = json.loads(path.read_text(encoding="utf-8"))
                identity = (
                    report.get("condition"),
                    report.get("client_mode"),
                    report.get("suite"),
                    report.get("task_id"),
                    report.get("initial_state_index"),
                )
                expected = (args.condition, args.client_mode, args.suite, task_id, initial_state_index)
                if (
                    identity != expected
                    or report.get("status") != "PASS"
                    or report.get("horizontal_flip_input") is not args.horizontal_flip_input
                    or report.get("deployment") != args.deployment_identity
                    or report.get("protocol") != args.protocol
                ):
                    raise ValueError(f"Cannot resume invalid episode report: {path}")
            else:
                report = run_episode(args, client, suite, task_id, initial_state_index)
                write_json_atomic(path, report)
            reports.append(report)
            print(
                f"[{args.condition}] {args.suite} task={task_id} initial={initial_state_index} "
                f"success={report['success']} steps={report['executed_policy_steps']}",
                flush=True,
            )
            if report["status"] != "PASS":
                raise SystemExit(1)

    summary = {
        "status": "PASS",
        "scope": "STAGE3E_ROLLOUT_BLOCK",
        "condition": args.condition,
        "client_mode": args.client_mode,
        "suite": args.suite,
        "task_start": args.task_start,
        "task_stop": args.task_stop,
        "initial_state_start": args.initial_state_start,
        "initial_state_stop": args.initial_state_stop,
        "episodes": len(reports),
        "successes": sum(report["success"] for report in reports),
        "diagnostic_success_rate": float(np.mean([report["success"] for report in reports])),
        "errors": sum(report["error"] is not None for report in reports),
        "noise_protocol": NOISE_PROTOCOL,
        "horizontal_flip_input": args.horizontal_flip_input,
        "deployment": args.deployment_identity,
        "protocol": args.protocol,
        "success_rate_claim_authorized": args.initial_state_start == 0 and args.initial_state_stop == 50,
    }
    write_json_atomic(block_summary_path(args), summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
