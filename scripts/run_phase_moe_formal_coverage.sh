#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/autodl-tmp/phase/action_conditioning/phase_moe_formal_rollout/coverage_v2_hflip
WORKTREE=/root/autodl-tmp/phase/por_action_worktree
PY=/root/autodl-tmp/slotvla_project/openpi/.venv/bin/python
BASE=/root/autodl-tmp/slotvla_project/checkpoints/torfa_v2_b35331c/pi05_libero_matched_flow/matched_flow_30k_seed42_b35331c_gpu0/29999
PHASE=/root/autodl-tmp/slotvla_project/checkpoints/phase_moe_formal_v1/phase_moe_pi05_libero_matched_flow/phase_moe_30k_seed42_official_manifest_v1/29999
PHASE_CK=/root/autodl-tmp/phase/stage1/p4_frozen_v1/checkpoints/p4_query_t8_language_seed_73.pt
PHASE_SHA=95dd43a3a2230077dd7a5f17ccc019b9f2c180588f73b39ebccdb2984e0c356c
LANG=/root/autodl-tmp/phase/preflight/features_pi05_libero/language_features.float16.npy
PROPRIO=/root/autodl-tmp/phase/preflight/proprio_dataset.npz
PHASE_CODE=/root/autodl-tmp/phase/stage1/p4_frozen_v1/code_snapshot
TORCH_PY=/root/autodl-tmp/phase/preflight/torch_env/bin/python
PHASE_WORKER=$WORKTREE/scripts/phase_query_worker.py

test ! -e "$ROOT"
mkdir -p "$ROOT/logs" "$ROOT/work" "$ROOT/results"
started_at=$(date -Is)
cat > "$ROOT/status.env" <<EOF
state=running
stage=phase_moe_formal_coverage
started_at=$started_at
EOF

cd "$WORKTREE"
export PYTHONPATH=$WORKTREE/src
pids=()
success=0

stop_servers() {
    for pid in "${pids[@]}"; do kill -INT "$pid" 2>/dev/null || true; done
    sleep 2
    for pid in "${pids[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
}

on_exit() {
    rc=$?
    stop_servers
    state=failed
    if [[ "$rc" -eq 0 && "$success" -eq 1 ]]; then state=complete; fi
    cat > "$ROOT/status.env" <<EOF
state=$state
stage=phase_moe_formal_coverage
exit_code=$rc
started_at=$started_at
finished_at=$(date -Is)
final_report=$ROOT/final_report.json
EOF
}
trap on_exit EXIT

CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false "$PY" scripts/serve_phase_moe_formal.py \
    --condition baseline_30k --port 8150 --checkpoint-dir "$BASE" \
    > "$ROOT/logs/baseline_server.log" 2>&1 < /dev/null &
base_pid=$!; pids+=("$base_pid")
CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false "$PY" scripts/serve_phase_moe_formal.py \
    --condition phase_moe_predicted --port 8151 --checkpoint-dir "$PHASE" \
    --language-features "$LANG" --phase-checkpoint "$PHASE_CK" \
    --phase-checkpoint-sha256 "$PHASE_SHA" --phase-code-dir "$PHASE_CODE" \
    --proprio-dataset "$PROPRIO" --torch-python "$TORCH_PY" --phase-worker "$PHASE_WORKER" \
    --work-dir "$ROOT/work" --telemetry "$ROOT/phase_moe_predicted_telemetry.jsonl" \
    > "$ROOT/logs/phase_moe_server.log" 2>&1 < /dev/null &
phase_pid=$!; pids+=("$phase_pid")

wait_ready() {
    local pid=$1 log=$2
    for _ in $(seq 1 240); do
        if ! kill -0 "$pid" 2>/dev/null; then tail -120 "$log"; return 1; fi
        if grep -q '"status": "READY"' "$log"; then return 0; fi
        sleep 1
    done
    tail -120 "$log"
    return 1
}
wait_ready "$base_pid" "$ROOT/logs/baseline_server.log"
wait_ready "$phase_pid" "$ROOT/logs/phase_moe_server.log"

export PYTHONPATH=$WORKTREE/packages/openpi-client/src:/root/autodl-tmp/slotvla_project/openpi/third_party/libero
export MUJOCO_GL=egl
run_condition() {
    local condition=$1 port=$2
    for suite in libero_spatial libero_object libero_goal libero_10; do
        "$PY" examples/libero/stage3e_rollout_client.py \
            --port "$port" --condition "$condition" --suite "$suite" \
            --task-start 0 --task-stop 10 --initial-state-start 0 --initial-state-stop 1 \
            --horizontal-flip-input \
            --output-dir "$ROOT/results/$condition/$suite" \
            > "$ROOT/logs/${condition}_${suite}_client.log" 2>&1
    done
}

run_condition baseline_30k 8150 &
baseline_client=$!
run_condition phase_moe_predicted 8151 &
phase_client=$!
baseline_rc=0; phase_rc=0
wait "$baseline_client" || baseline_rc=$?
wait "$phase_client" || phase_rc=$?
if [[ "$baseline_rc" -ne 0 || "$phase_rc" -ne 0 ]]; then
    echo "Coverage client failure: baseline=$baseline_rc phase_moe=$phase_rc" >&2
    exit 1
fi
stop_servers
pids=()
"$PY" scripts/finalize_phase_moe_coverage.py --root "$ROOT" > "$ROOT/finalizer.log" 2>&1
success=1
echo "[$(date -Is)] Phase-MoE formal coverage complete"
