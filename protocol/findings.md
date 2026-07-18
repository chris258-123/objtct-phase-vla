# Findings

## 2026-07-19: protocol setup

- Remote branch is `research/slotvla-pi05`.
- `uv.lock` already contains a user-owned registry mirror rewrite and is left
  dirty; it is not part of the protocol commit.
- The official pi0.5 path uses native JAX/NNX and a flow-matching squared-error
  objective in `openpi.models.pi0.Pi0.compute_loss`.
- TORFA will be integrated as a prefix adapter with fixed static shapes and a
  zero-initialized residual, preserving the baseline flow target.
- Trusted local LIBERO metadata loads must state `weights_only=False`; websocket
  first-compile latency must be handled by explicit client timeout settings.
- LIBERO+ is stored at `/root/autodl-tmp/slotvla_project/datasets/libero-plus`.
  HDF5 files contain lazy RGB/depth/segmentation/actions/state arrays; the
  adjacent `metainfo.json` contains per-demo `exo_boxes`/`ego_boxes` with
  semantic names and integer object IDs. The protocol therefore uses `K=8`
  object slots, `R=8` relation tokens, and three temporal frames while keeping
  a fixed 16-token structured prefix.

## Evidence status

No performance claim is made until G3/G4 matched experiments complete.
