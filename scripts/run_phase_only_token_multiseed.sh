#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/autodl-tmp/phase/action_conditioning/phase_only
WORK=/root/autodl-tmp/phase/por_action_worktree
PY=/root/autodl-tmp/slotvla_project/openpi/.venv/bin/python
CHECKPOINT=/root/autodl-tmp/slotvla_project/checkpoints/pi05_libero/params
VALIDATION=$ROOT/validation_2048.txt
OUT=$ROOT/centered_multiseed_v3
mkdir -p "$OUT/logs"

run_one() {
  local gpu="$1" seed="$2" condition="$3"
  mkdir -p "$OUT/seed_${seed}/${condition}"
  CUDA_VISIBLE_DEVICES="$gpu" JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
    PYTHONPATH="$WORK/src" "$PY" "$WORK/scripts/run_phase_only_matched.py" \
    --condition "phase_tokens_${condition}_seed${seed}" \
    --sidecar "$ROOT/sidecar_${condition}" --checkpoint "$CHECKPOINT" \
    --validation-sample-ids "$VALIDATION" --output-dir "$OUT/seed_${seed}/${condition}" \
    --steps 1000 --train-batch-size 4 --validation-batch-size 8 --seed "$seed" \
    > "$OUT/logs/seed_${seed}_${condition}.log" 2>&1
}

worker() {
  local gpu="$1" index=0
  for seed in 17 42 73; do
    for condition in zero oracle predicted shuffled; do
      if (( index % 2 == gpu )); then run_one "$gpu" "$seed" "$condition"; fi
      index=$((index + 1))
    done
  done
}

worker 0 & P0=$!
worker 1 & P1=$!
wait "$P0"
wait "$P1"
echo "PHASE_ONLY_TOKEN_COMPLETE $(date -Is)" > "$OUT/COMPLETE"
