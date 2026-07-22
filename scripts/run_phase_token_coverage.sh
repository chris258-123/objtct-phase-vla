#!/usr/bin/env bash
set -euo pipefail

WORK=/root/autodl-tmp/phase/por_action_worktree
PY=/root/autodl-tmp/slotvla_project/openpi/.venv/bin/python
ROOT=/root/autodl-tmp/phase/action_conditioning/phase_token_v1/coverage_v1_hflip
BASE=/root/autodl-tmp/slotvla_project/checkpoints/torfa_v2_b35331c/pi05_libero_matched_flow/matched_flow_30k_seed42_b35331c_gpu0/29999
ADAPTER=/root/autodl-tmp/phase/action_conditioning/phase_token_v1/formal_5k_seed42_staged_mix_v2/adapter_ema_step_5000.npz
SELECTION=/root/autodl-tmp/phase/action_conditioning/phase_token_v1/selected_candidate.json
PHASE_CK=/root/autodl-tmp/phase/stage1/p4_frozen_v1/checkpoints/p4_query_t8_language_seed_73.pt
PHASE_SHA=95dd43a3a2230077dd7a5f17ccc019b9f2c180588f73b39ebccdb2984e0c356c
LANG=/root/autodl-tmp/phase/preflight/features_pi05_libero/language_features.float16.npy
PROPRIO=/root/autodl-tmp/phase/preflight/proprio_dataset.npz
PHASE_CODE=/root/autodl-tmp/phase/stage1/p4_frozen_v1/code_snapshot
TORCH_PY=/root/autodl-tmp/phase/preflight/torch_env/bin/python
PHASE_WORKER=$WORK/scripts/phase_query_worker.py
BASELINE_RESULTS=/root/autodl-tmp/phase/action_conditioning/phase_moe_formal_rollout/coverage_v2_hflip/results/baseline_30k
PORT=8171

test ! -e "$ROOT"
mkdir -p "$ROOT/logs" "$ROOT/work" "$ROOT/results"
cp -a "$BASELINE_RESULTS" "$ROOT/results/baseline_30k"
SELECTION_SHA=$(sha256sum "$SELECTION" | cut -d ' ' -f 1)
started_at=$(date -Is)
cat > "$ROOT/status.env" <<EOF
state=running
stage=phase_token_coverage
started_at=$started_at
gpu=0
EOF

server_pid=""
success=0
on_exit() {
  rc=$?
  if [[ -n "$server_pid" ]]; then
    kill -INT "$server_pid" 2>/dev/null || true
    sleep 2
    kill -TERM "$server_pid" 2>/dev/null || true
  fi
  state=failed
  if [[ "$rc" -eq 0 && "$success" -eq 1 ]]; then state=complete; fi
  cat > "$ROOT/status.env" <<EOF
state=$state
stage=phase_token_coverage
exit_code=$rc
started_at=$started_at
finished_at=$(date -Is)
final_report=$ROOT/final_report.json
EOF
}
trap on_exit EXIT

cd "$WORK"
export PYTHONPATH=$WORK/src:$WORK/scripts
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false "$PY" scripts/serve_phase_token_formal.py \
  --condition phase_token_predicted --port "$PORT" --checkpoint-dir "$BASE" \
  --adapter "$ADAPTER" --selection-manifest "$SELECTION" \
  --selection-manifest-sha256 "$SELECTION_SHA" \
  --language-features "$LANG" --phase-checkpoint "$PHASE_CK" \
  --phase-checkpoint-sha256 "$PHASE_SHA" --phase-code-dir "$PHASE_CODE" \
  --proprio-dataset "$PROPRIO" --torch-python "$TORCH_PY" --phase-worker "$PHASE_WORKER" \
  --work-dir "$ROOT/work" --telemetry "$ROOT/telemetry.jsonl" \
  > "$ROOT/logs/server.log" 2>&1 < /dev/null &
server_pid=$!

for _ in $(seq 1 300); do
  if ! kill -0 "$server_pid" 2>/dev/null; then tail -150 "$ROOT/logs/server.log"; exit 1; fi
  if grep -q '"status": "READY"' "$ROOT/logs/server.log"; then break; fi
  sleep 1
done
grep -q '"status": "READY"' "$ROOT/logs/server.log"

export PYTHONPATH=$WORK/packages/openpi-client/src:/root/autodl-tmp/slotvla_project/openpi/third_party/libero
export MUJOCO_GL=egl
for suite in libero_spatial libero_object libero_goal libero_10; do
  "$PY" examples/libero/stage3e_rollout_client.py --port "$PORT" \
    --condition phase_token_predicted --suite "$suite" --task-start 0 --task-stop 10 \
    --initial-state-start 0 --initial-state-stop 1 --horizontal-flip-input \
    --output-dir "$ROOT/results/phase_token_predicted/$suite" \
    > "$ROOT/logs/${suite}_client.log" 2>&1
done

"$PY" scripts/finalize_phase_moe_coverage.py --root "$ROOT" \
  --phase-condition phase_token_predicted > "$ROOT/finalizer.log" 2>&1
success=1
