# Research Log

## 2026-07-19 - protocol

- Branch: `research/slotvla-pi05`.
- Baseline commit at protocol start: `15a9616`.
- Pre-existing dirty file: `uv.lock` (registry URL mirror rewrite); preserved.
- Protocol objective: native JAX/NNX TORFA on pi0.5 LIBERO with matched baseline.
- Gate order: G0 -> G1 -> G2 -> G3 -> G4.
- No result commit or performance claim exists at this point.

## 2026-07-19 - protocol revision

- G1 schema inspection found four LIBERO+ suites under
  `/root/autodl-tmp/slotvla_project/datasets/libero-plus`.
- HDF5 schema: `data/demo_i/obs/{agentview,eye_in_hand}_{rgb,depth,seg}` plus
  actions and robot state arrays. `metainfo.json` stores task text, success,
  and per-frame-view `exo_boxes`/`ego_boxes` as `{name: [object_id, xywh]}`.
- Revised TORFA allocation: `K=8`, `R=8`, `H=3`, fixed 16 structured tokens.
  This covers the observed multi-object scenes without increasing the prefix
  length beyond the planned budget.
