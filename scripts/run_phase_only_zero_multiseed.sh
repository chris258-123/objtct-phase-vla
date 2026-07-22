#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/autodl-tmp/phase/action_conditioning/phase_only
WORK=/root/autodl-tmp/phase/por_action_worktree
PY=/root/autodl-tmp/slotvla_project/openpi/.venv/bin/python
CHECKPOINT=/root/autodl-tmp/slotvla_project/checkpoints/pi05_libero/params
OUT=$ROOT/zero_control_v1
mkdir -p "$OUT/logs"

run_one() {
  local gpu="$1" seed="$2"
  CUDA_VISIBLE_DEVICES="$gpu" JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
    PYTHONPATH="$WORK/src" "$PY" "$WORK/scripts/run_phase_only_matched.py" \
    --condition "zero_seed${seed}" --sidecar "$ROOT/sidecar_zero" \
    --checkpoint "$CHECKPOINT" --validation-sample-ids "$ROOT/validation_2048.txt" \
    --output-dir "$OUT/seed_${seed}/zero" --steps 1000 \
    --train-batch-size 4 --validation-batch-size 8 --seed "$seed" \
    > "$OUT/logs/seed_${seed}_zero.log" 2>&1
}

run_one 0 17 & P0=$!
run_one 1 42 & P1=$!
wait "$P0"
wait "$P1"
run_one 0 73
echo "PHASE_ONLY_ZERO_COMPLETE $(date -Is)" > "$OUT/COMPLETE"
