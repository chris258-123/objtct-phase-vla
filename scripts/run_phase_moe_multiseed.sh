#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/autodl-tmp/phase/action_conditioning/phase_only
WORK=/root/autodl-tmp/phase/por_action_worktree
PY=/root/autodl-tmp/slotvla_project/openpi/.venv/bin/python
CHECKPOINT=/root/autodl-tmp/slotvla_project/checkpoints/pi05_libero/params
VALIDATION=$ROOT/validation_2048.txt
OUT=/root/autodl-tmp/phase/action_conditioning/phase_moe_v1/multiseed_v1
mkdir -p "$OUT/logs"

run_one() {
  local gpu="$1" seed="$2" condition="$3" sidecar="$4"
  mkdir -p "$OUT/seed_${seed}/${condition}"
  CUDA_VISIBLE_DEVICES="$gpu" JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
    PYTHONPATH="$WORK/src:$WORK/scripts" "$PY" "$WORK/scripts/run_phase_moe_matched.py" \
    --condition "$condition" --train-sidecar "$ROOT/$sidecar" --eval-sidecar-root "$ROOT" \
    --checkpoint "$CHECKPOINT" --validation-sample-ids "$VALIDATION" \
    --output-dir "$OUT/seed_${seed}/${condition}" --steps 1000 --warmup-steps 200 \
    --train-batch-size 4 --validation-batch-size 8 --seed "$seed" \
    > "$OUT/logs/seed_${seed}_${condition}.log" 2>&1
}

worker_oracle() {
  for seed in 17 42 73; do run_one 0 "$seed" oracle_train sidecar_oracle; done
}

worker_uniform() {
  for seed in 17 42 73; do run_one 1 "$seed" uniform_train sidecar_uniform; done
}

worker_oracle & P0=$!
worker_uniform & P1=$!
wait "$P0"
wait "$P1"
touch "$OUT/COMPLETE"
