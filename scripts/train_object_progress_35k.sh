#!/usr/bin/env bash
# Launch the released 35k action-conditioner training configuration.
set -euo pipefail

project_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
env_file=${OBJECT_PHASE_ENV:-"$project_root/configs/object_progress.env"}
[[ -r "$env_file" ]] || { echo "Missing environment file: $env_file" >&2; exit 1; }
# shellcheck source=/dev/null
set -a
source "$env_file"
set +a

export PYTHONPATH="$PROJECT_ROOT/src:$PROJECT_ROOT/packages/openpi-client/src:$PROJECT_ROOT/scripts${PYTHONPATH:+:$PYTHONPATH}"
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.9}

"$JAX_PYTHON" "$PROJECT_ROOT/scripts/validate_object_progress_setup.py" --mode train

exp_name=${EXP_NAME:-oof_full35k_seed42_v1}
mkdir -p "$CHECKPOINT_ROOT" "$RUN_ROOT/evidence"

exec "$JAX_PYTHON" "$PROJECT_ROOT/scripts/train.py" object_phase_pi05_libero_matched_flow \
  --exp-name "$exp_name" \
  --checkpoint-base-dir "$CHECKPOINT_ROOT" \
  --evidence-path "$RUN_ROOT/evidence/${exp_name}.jsonl" \
  --data.root "$LIBERO_PLUS_ROOT" \
  --data.index-path "$LIBERO_PLUS_INDEX" \
  --data.object-progress-sidecar-path "$OBJECT_PROGRESS_ACTION_SIDECAR" \
  --data.object-progress-annotation-approval-report-path "$OBJECT_PROGRESS_ANNOTATION_REPORT" \
  --data.object-progress-query-index-report-path "$OBJECT_PROGRESS_QUERY_INDEX_REPORT" \
  --data.assets.assets-dir "$PI05_LIBERO_CHECKPOINT/assets" \
  --weight-loader.params-path "$PI05_LIBERO_CHECKPOINT/params" \
  "$@"
