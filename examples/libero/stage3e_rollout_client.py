"""Run a resumable matched LIBERO rollout block for one condition and suite."""

from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
import math
from pathlib import Path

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
FROZEN_PROTOCOL = {
    "horizontal_flip_input": False,
    "initial_states_per_task": 10,
    "max_policy_steps": MAX_POLICY_STEPS,
    "noise_protocol": NOISE_PROTOCOL,
    "replan_steps": 5,
    "seed": 7,
    "suites": list(MAX_POLICY_STEPS),
    "tasks_per_suite": 10,
    "wait_steps": 10,
}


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


def expected_noise_sha256(rollout_key: str) -> str:
    digest = hashlib.sha256(f"{NOISE_PROTOCOL}|{rollout_key}".encode()).digest()
    seed = int.from_bytes(digest[:8], "little")
    noise = np.random.default_rng(seed).standard_normal((10, 32), dtype=np.float32)
    return hashlib.sha256(noise.tobytes()).hexdigest()


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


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
    noise_hashes = []
    queries = 0
    executed = 0
    done = False
    error = None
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
            if not action_plan:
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
                if result.get("matched_rollout_key") != rollout_key:
                    raise ValueError("Server returned a different matched rollout key")
                expected_noise = expected_noise_sha256(rollout_key)
                if result.get("matched_noise_sha256") != expected_noise:
                    raise ValueError("Server returned a different matched noise SHA")
                if result.get("matched_noise_protocol") != NOISE_PROTOCOL:
                    raise ValueError("Server returned a different matched noise protocol")
                if args.client_mode == stage3e_client.OBJECT_PROGRESS_CLIENT_MODE:
                    expected_state = {"episode_id": episode_id, "request_index": queries}
                    if result.get("object_progress_state") != expected_state:
                        raise ValueError("Server returned a different object-progress episode/request state")
                noise_hashes.append(expected_noise)
                chunk = np.asarray(result["actions"], dtype=np.float64)
                if chunk.shape[0] < args.replan_steps or chunk.shape[1] != 7 or not np.isfinite(chunk).all():
                    raise ValueError(f"Invalid action chunk: {chunk.shape}")
                action_plan.extend(chunk[: args.replan_steps])
                queries += 1
            action = np.asarray(action_plan.popleft(), dtype=np.float64)
            action_digest.update(action.tobytes())
            obs, _, done, _ = env.step(action.tolist())
            client.record_executed_action(action.astype(np.float32))
            executed += 1
    except Exception as exc:
        error = repr(exc)
    finally:
        env.close()
    return {
        "status": "PASS" if error is None and queries > 0 else "FAIL",
        "condition": args.condition,
        "client_mode": args.client_mode,
        "suite": args.suite,
        "task_id": task_id,
        "task_description": str(task.language),
        "initial_state_index": initial_state_index,
        "initial_state_sha256": hashlib.sha256(np.asarray(initial_state).tobytes()).hexdigest(),
        "env_seed": args.seed,
        "wait_steps": args.wait_steps,
        "max_policy_steps": MAX_POLICY_STEPS[args.suite],
        "replan_steps": args.replan_steps,
        "horizontal_flip_input": args.horizontal_flip_input,
        "queries": queries,
        "executed_policy_steps": executed,
        "success": bool(done),
        "action_sequence_sha256": action_digest.hexdigest(),
        "noise_protocol": NOISE_PROTOCOL,
        "noise_sha256_by_query": noise_hashes,
        "deployment": args.deployment_identity,
        "protocol": FROZEN_PROTOCOL,
        "error": error,
    }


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
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--wait-steps", type=int, default=10)
    parser.add_argument("--replan-steps", type=int, default=5)
    parser.add_argument("--horizontal-flip-input", action="store_true")
    args = parser.parse_args()
    if not (0 <= args.initial_state_start < args.initial_state_stop <= 50):
        raise ValueError("Initial-state range must be a non-empty subset of [0, 50)")
    if not (0 <= args.task_start < args.task_stop <= 10):
        raise ValueError("Task range must be a non-empty subset of [0, 10)")
    if args.replan_steps != 5 or args.wait_steps != 10 or args.seed != 7:
        raise ValueError("Stage 3E runtime settings are frozen")
    if args.client_mode == stage3e_client.OBJECT_PROGRESS_CLIENT_MODE and args.horizontal_flip_input:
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
                    or report.get("protocol") != FROZEN_PROTOCOL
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
        "protocol": FROZEN_PROTOCOL,
        "success_rate_claim_authorized": args.initial_state_start == 0 and args.initial_state_stop == 50,
    }
    write_json_atomic(
        args.output_dir / f"block_{args.initial_state_start:02d}_{args.initial_state_stop:02d}_summary.json",
        summary,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
