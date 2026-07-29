#!/usr/bin/env bash
# Start the released 35k Object-Progress policy on the local host.
set -euo pipefail

project_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
env_file=${OBJECT_PHASE_ENV:-"$project_root/configs/object_progress.env"}
[[ -r "$env_file" ]] || { echo "Missing environment file: $env_file" >&2; exit 1; }
# shellcheck source=/dev/null
set -a
source "$env_file"
set +a

export PYTHONPATH="$PROJECT_ROOT/src:$PROJECT_ROOT/packages/openpi-client/src:$PROJECT_ROOT/scripts${PYTHONPATH:+:$PYTHONPATH}"
export XLA_PYTHON_CLIENT_PREALLOCATE=${XLA_PYTHON_CLIENT_PREALLOCATE:-false}

"$JAX_PYTHON" "$PROJECT_ROOT/scripts/validate_object_progress_setup.py" --mode serve
mkdir -p "$OBJECT_PROGRESS_DEPLOYMENT/worker"

exec "$JAX_PYTHON" "$PROJECT_ROOT/scripts/serve_object_progress_online.py" \
  --checkpoint-dir "$OBJECT_PROGRESS_CHECKPOINT" \
  --base-config pi05_libero \
  --host "${HOST:-127.0.0.1}" \
  --port "${PORT:-8302}" \
  --torch-python "$TORCH_PYTHON" \
  --torch-worker "$PROJECT_ROOT/scripts/object_progress_torch_worker.py" \
  --worker-dir "$OBJECT_PROGRESS_DEPLOYMENT/worker" \
  --progress-checkpoint "$OBJECT_PROGRESS_DEPLOYMENT/query/selected.pt" \
  --progress-checkpoint-sha256 unverified \
  --detector-checkpoint "$OBJECT_PROGRESS_DEPLOYMENT/detector/selected.pt" \
  --detector-checkpoint-sha256 unverified \
  --language-features "$OBJECT_PROGRESS_CANONICAL_ROOT/features_pi05/language_features.float16.npy" \
  --language-features-sha256 unverified \
  --normalization-json "$OBJECT_PROGRESS_DEPLOYMENT/query/normalization.json" \
  --normalization-sha256 unverified \
  --progress-config-json "$OBJECT_PROGRESS_DEPLOYMENT/query/run_config.json" \
  --progress-config-sha256 unverified \
  --source-fingerprints-json "$OBJECT_PROGRESS_DEPLOYMENT/query/source_fingerprints.json" \
  --source-fingerprints-sha256 unverified \
  --proposal-report "$OBJECT_PROGRESS_DEPLOYMENT/proposals.report.json" \
  --proposal-report-sha256 unverified \
  --learned-slots-report "$OBJECT_PROGRESS_DEPLOYMENT/learned_slots/report.json" \
  --learned-slots-report-sha256 unverified \
  --manifest-sha256 unverified \
  --proposal-code-dir "$PROJECT_ROOT/scripts" \
  --proprio-dataset "$OBJECT_PROGRESS_CANONICAL_ROOT/proprio_dataset.npz" \
  --torch-device "${TORCH_DEVICE:-cuda:0}" \
  --action-input-orientation "${ACTION_INPUT_ORIENTATION:-canonical_unflipped}" \
  --deployment-manifest "$OBJECT_PROGRESS_DEPLOYMENT/deployment_manifest.json" \
  --skip-provenance-checks
