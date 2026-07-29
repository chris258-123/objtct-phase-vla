#!/usr/bin/env bash
set -euo pipefail

run_root=/root/autodl-tmp/phase/object_progress_action_runs/libero_formal_2000_35k_action_unflipped_n6_20260727_v1
worktree=/root/autodl-tmp/phase/unified_architecture_worktree
python_bin=/root/autodl-tmp/slotvla_project/openpi/.venv/bin/python
torch_python=/root/autodl-tmp/slotvla_project/slot-vla/.venv/bin/python
manifest=/root/autodl-tmp/phase/object_progress_deployment_refit_v3_full1443/deployment_manifest.json
checkpoint=/root/autodl-tmp/phase/object_progress_action_runs/object_phase_pi05_libero_matched_flow/oof_full35k_seed42_v1/34999
torch_worker=/root/autodl-tmp/phase/unified_architecture_worktree/scripts/object_progress_torch_worker.py
worker_dir=/root/autodl-tmp/phase/object_progress_deployment_refit_v3_full1443/worker
log_dir=$run_root/logs
port=8450

export PYTHONPATH="$worktree/src:$worktree/packages/openpi-client/src:$worktree/scripts:/root/autodl-tmp/slotvla_project/openpi/third_party/libero"
export CUDA_VISIBLE_DEVICES=0
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

exec > >(tee -a "$log_dir/tmux_resume.log") 2>&1

server_pid=
client_pid=
cleanup() {
  status=$?
  if [[ -n "${client_pid:-}" ]]; then kill -TERM "$client_pid" 2>/dev/null || true; fi
  if [[ -n "${server_pid:-}" ]]; then kill -TERM "$server_pid" 2>/dev/null || true; fi
  wait "${client_pid:-}" 2>/dev/null || true
  wait "${server_pid:-}" 2>/dev/null || true
  exit "$status"
}
trap cleanup EXIT INT TERM

echo "TMUX_RESUME_START $(date -u +%Y-%m-%dT%H:%M:%SZ)"
"$python_bin" "$worktree/scripts/serve_object_progress_deployment.py" \
  --deployment-manifest "$manifest" \
  --checkpoint-dir "$checkpoint" \
  --torch-python "$torch_python" \
  --torch-worker "$torch_worker" \
  --worker-dir "$worker_dir" \
  --base-config pi05_libero \
  --host 127.0.0.1 \
  --port "$port" \
  --torch-device cuda:0 \
  --action-input-orientation canonical_unflipped \
  > "$log_dir/server_tmux_resume.log" 2>&1 &
server_pid=$!

ready=0
for _ in $(seq 1 180); do
  if ! kill -0 "$server_pid" 2>/dev/null; then
    tail -100 "$log_dir/server_tmux_resume.log" >&2
    exit 3
  fi
  if rg -q "server listening on 127.0.0.1:$port" "$log_dir/server_tmux_resume.log"; then
    ready=1
    break
  fi
  sleep 2
done
if [[ "$ready" != 1 ]]; then
  echo "tmux resume server did not become ready" >&2
  exit 4
fi

run_block() {
  local task=$1
  local initial_start=$2
  local initial_stop=$3
  local label
  label=$(printf 'libero_10_resume_task_%02d_%02d_%02d' "$task" "$initial_start" "$initial_stop")
  echo "BLOCK_START task=$task initial=$initial_start..$((initial_stop - 1))"
  "$python_bin" "$worktree/examples/libero/stage3e_rollout_client.py" \
    --host 127.0.0.1 \
    --port "$port" \
    --condition object_progress_35k_action_unflipped_n6_formal \
    --deployment-manifest "$manifest" \
    --client-mode object_progress_online_v2 \
    --output-dir "$run_root/results/libero_10" \
    --suite libero_10 \
    --task-start "$task" \
    --task-stop "$((task + 1))" \
    --initial-state-start "$initial_start" \
    --initial-state-stop "$initial_stop" \
    --trace-dir "$run_root/traces" \
    --seed 7 \
    --wait-steps 10 \
    --replan-steps 6 \
    2>&1 | tee "$log_dir/${label}.log"
  echo "BLOCK_COMPLETE task=$task initial=$initial_start..$((initial_stop - 1))"
}

# Walk every task boundary and run only missing contiguous ranges.
for task in $(seq 0 9); do
  task_dir="$run_root/results/libero_10/task_$(printf '%02d' "$task")"
  i=0
  while [[ "$i" -lt 50 ]]; do
    result="$task_dir/initial_$(printf '%02d' "$i").json"
    if [[ -f "$result" ]]; then
      i=$((i + 1))
      continue
    fi
    start=$i
    while [[ "$i" -lt 50 && ! -f "$task_dir/initial_$(printf '%02d' "$i").json" ]]; do
      i=$((i + 1))
    done
    run_block "$task" "$start" "$i"
  done
done

echo "TMUX_RESUME_COMPLETE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
