#!/usr/bin/env bash
# Reproduce the 400-episode (4 x 10 x 10) matched-noise Object-Progress evaluation.
set -euo pipefail

project_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
env_file=${OBJECT_PHASE_ENV:-"$project_root/configs/object_progress.env"}
[[ -r "$env_file" ]] || { echo "Missing environment file: $env_file" >&2; exit 1; }
# shellcheck source=/dev/null
set -a
source "$env_file"
set +a

export PYTHONPATH="$PROJECT_ROOT/src:$PROJECT_ROOT/packages/openpi-client/src:$PROJECT_ROOT/scripts:$LIBERO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export MUJOCO_GL=${MUJOCO_GL:-egl}
export PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
export XLA_PYTHON_CLIENT_PREALLOCATE=${XLA_PYTHON_CLIENT_PREALLOCATE:-false}

mkdir -p "$RUN_ROOT"
"$JAX_PYTHON" "$PROJECT_ROOT/scripts/validate_object_progress_setup.py" --mode rollout

port=${PORT:-8302}
run_name=${RUN_NAME:-"object_progress_35k_400_$(date -u +%Y%m%dT%H%M%SZ)"}
output_root="$RUN_ROOT/$run_name"
mkdir -p "$output_root/logs"

HOST=127.0.0.1 PORT="$port" ACTION_INPUT_ORIENTATION=canonical_unflipped \
  "$PROJECT_ROOT/scripts/serve_object_progress_release.sh" >"$output_root/logs/server.log" 2>&1 &
server_pid=$!
cleanup() { kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

ready=false
for _ in $(seq 1 120); do
  if "$JAX_PYTHON" - "$port" <<'PY'
import socket
import sys
with socket.create_connection(("127.0.0.1", int(sys.argv[1])), timeout=1):
    pass
PY
  then
    ready=true
    break
  fi
  sleep 2
done
[[ "$ready" == true ]] || { echo "Policy server did not become ready" >&2; exit 1; }

for suite in libero_spatial libero_object libero_goal libero_10; do
  "$JAX_PYTHON" "$PROJECT_ROOT/examples/libero/stage3e_rollout_client.py" \
    --host 127.0.0.1 --port "$port" \
    --condition object_progress_35k_action_unflipped \
    --deployment-manifest "$OBJECT_PROGRESS_DEPLOYMENT/deployment_manifest.json" \
    --client-mode object_progress_online_v2 \
    --output-dir "$output_root/$suite" \
    --suite "$suite" --task-start 0 --task-stop 10 \
    --initial-state-start 0 --initial-state-stop 10 \
    --seed 7 --wait-steps 10 --action-horizon 10 --replan-steps 5 \
    >"$output_root/logs/${suite}_client.log" 2>&1
done

echo "Completed rollout: $output_root"
