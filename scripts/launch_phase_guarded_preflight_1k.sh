#!/usr/bin/env bash
set -euo pipefail

WORK=/root/autodl-tmp/phase/por_action_worktree
PY=/root/autodl-tmp/slotvla_project/openpi/.venv/bin/python
ROOT=/root/autodl-tmp/phase/action_conditioning/phase_guarded_v1
OUTPUT=$ROOT/preflight_1k_seed42_v1
STATUS=$ROOT/preflight_1k_seed42_v1.status.env
LOG=$ROOT/preflight_1k_seed42_v1.train.log
VALIDATION=$ROOT/validation_2048_official.txt
PREDICTED=/root/autodl-tmp/phase/action_conditioning/phase_only/sidecar_predicted_official_manifest_v1
SHUFFLED=/root/autodl-tmp/phase/action_conditioning/phase_only/sidecar_shuffled_official_manifest_v1

if [[ -e "$OUTPUT" ]]; then
  echo "Refusing to overwrite $OUTPUT" >&2
  exit 1
fi

sha256sum \
  "$WORK/src/openpi/models/phase_guarded.py" \
  "$WORK/src/openpi/models/pi0.py" \
  "$WORK/src/openpi/models/pi0_config.py" \
  "$WORK/src/openpi/training/config.py" \
  "$WORK/scripts/train.py" \
  "$WORK/scripts/run_phase_guarded_preflight.py" \
  "$VALIDATION" \
  > "$ROOT/preflight_1k_seed42_v1.code_sha256.txt"

cat > "$STATUS" <<EOF
state=running
stage=phase_guarded_preflight_1k
started_at=$(date -Is)
gpu=0
output=$OUTPUT
EOF

set +e
cd "$WORK"
CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=src \
  "$PY" scripts/run_phase_guarded_preflight.py \
  --output-dir "$OUTPUT" \
  --validation-ids "$VALIDATION" \
  --predicted-sidecar "$PREDICTED" \
  --shuffled-sidecar "$SHUFFLED" \
  --steps 1000 > "$LOG" 2>&1
EXIT_CODE=$?
set -e

STATE=failed
if [[ "$EXIT_CODE" -eq 0 && -f "$OUTPUT/report.json" ]]; then
  STATE=complete
fi
cat > "$STATUS" <<EOF
state=$STATE
stage=phase_guarded_preflight_1k
exit_code=$EXIT_CODE
finished_at=$(date -Is)
gpu=0
output=$OUTPUT
report=$OUTPUT/report.json
EOF
exit "$EXIT_CODE"
