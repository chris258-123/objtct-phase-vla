"""Run one frozen LIBERO episode against a Stage 3C policy server."""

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
from openpi_client import websocket_client_policy


DUMMY_ACTION = [0.0] * 6 + [-1.0]


def axis_angle(quat):
    quat = quat.copy()
    quat[3] = np.clip(quat[3], -1, 1)
    denominator = np.sqrt(1 - quat[3] * quat[3])
    if math.isclose(denominator, 0):
        return np.zeros(3)
    return quat[:3] * 2 * math.acos(quat[3]) / denominator


def state_from_obs(obs):
    return np.concatenate((obs["robot0_eef_pos"], axis_angle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--initial-state-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--wait-steps", type=int, default=10)
    parser.add_argument("--max-policy-steps", type=int, default=220)
    parser.add_argument("--replan-steps", type=int, default=10)
    args = parser.parse_args()
    np.random.seed(args.seed)
    suite = benchmark.get_benchmark_dict()[args.suite]()
    task = suite.get_task(args.task_id)
    initial_state = suite.get_task_init_states(args.task_id)[args.initial_state_index]
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
    env.seed(args.seed)
    env.reset()
    obs = env.set_init_state(initial_state)
    client = websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    base_history = deque(maxlen=8)
    wrist_history = deque(maxlen=8)
    state_history = deque(maxlen=8)
    action_plan = deque()
    action_digest = hashlib.sha256()
    queries = 0
    executed = 0
    done = False
    error = None
    try:
        for _ in range(args.wait_steps):
            obs, _, done, _ = env.step(DUMMY_ACTION)
        while executed < args.max_policy_steps and not done:
            base = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1], dtype=np.uint8)
            wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1], dtype=np.uint8)
            state = state_from_obs(obs).astype(np.float32)
            base_history.append(base); wrist_history.append(wrist); state_history.append(state)
            while len(base_history) < 8:
                base_history.appendleft(base); wrist_history.appendleft(wrist); state_history.appendleft(state)
            if not action_plan:
                element = {
                    "observation/image": base,
                    "observation/wrist_image": wrist,
                    "observation/state": state,
                    "prompt": str(task.language),
                    "por_history": {
                        "base": np.stack(base_history),
                        "wrist": np.stack(wrist_history),
                        "state": np.stack(state_history),
                    },
                }
                chunk = np.asarray(client.infer(element)["actions"], dtype=np.float64)
                if chunk.shape[0] < args.replan_steps or chunk.shape[1] != 7 or not np.isfinite(chunk).all():
                    raise ValueError(f"Invalid action chunk: {chunk.shape}")
                action_plan.extend(chunk[: args.replan_steps])
                queries += 1
            action = np.asarray(action_plan.popleft(), dtype=np.float64)
            action_digest.update(action.tobytes())
            obs, _, done, _ = env.step(action.tolist())
            executed += 1
    except Exception as exc:
        error = repr(exc)
    finally:
        env.close()
    report = {
        "status": "PASS" if error is None and queries > 0 else "FAIL",
        "scope": "SINGLE_EPISODE_INFRASTRUCTURE_SMOKE_NO_SUCCESS_RATE_CLAIM",
        "condition": args.condition,
        "suite": args.suite,
        "task_id": args.task_id,
        "task_description": str(task.language),
        "initial_state_index": args.initial_state_index,
        "initial_state_sha256": hashlib.sha256(np.asarray(initial_state).tobytes()).hexdigest(),
        "seed": args.seed,
        "wait_steps": args.wait_steps,
        "max_policy_steps": args.max_policy_steps,
        "replan_steps": args.replan_steps,
        "queries": queries,
        "executed_policy_steps": executed,
        "environment_done": bool(done),
        "action_sequence_sha256": action_digest.hexdigest(),
        "error": error,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(report, indent=2, sort_keys=True))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
