#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/autodl-tmp/phase/action_conditioning/phase_only
WORK=/root/autodl-tmp/phase/por_action_worktree
PY=/root/autodl-tmp/slotvla_project/openpi/.venv/bin/python
CHECKPOINT=/root/autodl-tmp/slotvla_project/checkpoints/pi05_libero/params
VALIDATION=$ROOT/validation_2048.txt
LOGDIR=$ROOT/multiseed_v1/logs
OUTDIR=$ROOT/multiseed_v1
mkdir -p "$LOGDIR" "$OUTDIR"

run_one() {
  local gpu="$1" seed="$2" condition="$3"
  local sidecar="$ROOT/sidecar_${condition}"
  local out="$OUTDIR/seed_${seed}/${condition}"
  mkdir -p "$out"
  CUDA_VISIBLE_DEVICES="$gpu" JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
    PYTHONPATH="$WORK/src" "$PY" "$WORK/scripts/run_phase_only_matched.py" \
    --condition "${condition}_seed${seed}" \
    --sidecar "$sidecar" \
    --checkpoint "$CHECKPOINT" \
    --validation-sample-ids "$VALIDATION" \
    --output-dir "$out" \
    --steps 1000 --train-batch-size 4 --validation-batch-size 8 --seed "$seed" \
    > "$LOGDIR/seed_${seed}_${condition}.log" 2>&1
}

worker() {
  local gpu="$1"
  local index=0
  for seed in 17 42 73; do
    for condition in oracle predicted uniform shuffled; do
      if (( index % 2 == gpu )); then
        run_one "$gpu" "$seed" "$condition"
      fi
      index=$((index + 1))
    done
  done
}

worker 0 & PID0=$!
worker 1 & PID1=$!
wait "$PID0"
wait "$PID1"
echo "PHASE_ONLY_MULTISEED_COMPLETE $(date -Is)" > "$OUTDIR/COMPLETE"
