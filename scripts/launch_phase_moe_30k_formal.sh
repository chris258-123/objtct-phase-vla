#!/usr/bin/env bash
set -euo pipefail

WORK=/root/autodl-tmp/phase/por_action_worktree
PY=/root/autodl-tmp/slotvla_project/openpi/.venv/bin/python
RUN=/root/autodl-tmp/phase/phase_moe_30k_formal_v1
CHECKPOINT_BASE=/root/autodl-tmp/slotvla_project/checkpoints/phase_moe_formal_v1
EXP=phase_moe_30k_seed42_official_manifest_v1
mkdir -p "$RUN"

COMMAND="$PY scripts/train.py phase_moe_pi05_libero_matched_flow --exp-name $EXP --checkpoint-base-dir $CHECKPOINT_BASE --num-train-steps 30000 --save-interval 5000 --keep-period 10000 --log-interval 100 --no-wandb-enabled --overwrite"
printf '%s\n' "$COMMAND" > "$RUN/command.txt"
sha256sum \
  "$WORK/src/openpi/models/phase_moe.py" \
  "$WORK/src/openpi/models/pi0.py" \
  "$WORK/src/openpi/models/pi0_config.py" \
  "$WORK/src/openpi/training/config.py" \
  "$WORK/scripts/train.py" \
  > "$RUN/code_sha256.txt"

cat > "$RUN/status.env" <<EOF
state=running
stage=phase_moe_30k
started_at=$(date -Is)
gpu=1
EOF

set +e
cd "$WORK"
CUDA_VISIBLE_DEVICES=1 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=src \
  "$PY" scripts/train.py phase_moe_pi05_libero_matched_flow \
  --exp-name "$EXP" --checkpoint-base-dir "$CHECKPOINT_BASE" \
  --num-train-steps 30000 --save-interval 5000 --keep-period 10000 --log-interval 100 \
  --no-wandb-enabled --overwrite > "$RUN/train.log" 2>&1
EXIT_CODE=$?
set -e

FINAL_PARAMS="$CHECKPOINT_BASE/phase_moe_pi05_libero_matched_flow/$EXP/29999/params"
STATE=failed
if [[ "$EXIT_CODE" -eq 0 && -d "$FINAL_PARAMS" ]]; then STATE=complete; fi
cat > "$RUN/status.env" <<EOF
state=$STATE
stage=phase_moe_30k
exit_code=$EXIT_CODE
finished_at=$(date -Is)
gpu=1
final_params=$FINAL_PARAMS
EOF
exit "$EXIT_CODE"
