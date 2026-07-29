#!/usr/bin/env bash
# Set up the code checkout only. Checkpoints and datasets stay in ARTIFACT_ROOT.
set -euo pipefail

project_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project_root"

command -v uv >/dev/null || { echo 'uv is required: https://docs.astral.sh/uv/' >&2; exit 1; }
git submodule update --init --recursive
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .

if [[ ! -e configs/object_progress.env ]]; then
  cp configs/object_progress.env.example configs/object_progress.env
  echo 'Created configs/object_progress.env; set its artifact paths before running.'
else
  echo 'Kept existing configs/object_progress.env.'
fi
