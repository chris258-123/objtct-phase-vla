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
  semantic names and integer object IDs. The protocol therefore uses
  `Kperc=16` perception slots, selects `Kact=8` action slots, and creates
  `R=8` relation tokens over three temporal frames. The selected objects and
  relations form the fixed 16-token structured representation.

## Evidence status

No performance claim is made until G3/G4 matched experiments complete.

## 2026-07-19: G0-G2 evidence

- G1 index contains 272,136 deterministic frame entries across the four
  LIBERO+ suites. The source fingerprint is
  `d9c4bfaa8db82788f98c80108b957c32867654638a32bd126ea774bbffc1df67`.
- Early-frame history uses explicit per-frame HDF5 gathers because h5py does
  not accept repeated fancy indices. The schema test covers frame zero and
  verifies 8D state, 7D actions, 3x2x8x4 boxes, segmentation, and integer IDs.
- TORFA standalone and pi0.5 prefix smoke tests are finite under eager and
  `jax.jit`; temporal slot state is `(batch, 3, 8, embedding_dim)`, and the
  zero-initialized residual is exactly zero.
- Forward output is label-independent: boxes/masks/IDs are deleted from the
  TORFA forward path and are used only in the auxiliary box loss.
- The local pi05_libero checkpoint loads into the TORFA parameter tree with
  exact shapes/dtypes; missing TORFA leaves remain target initialization.
- A batch-size-8 transformed loader smoke exceeded 180 seconds and was killed;
  this is an unresolved throughput risk, not a successful training result.

## 2026-07-19: G3 pilot

- A real-data TORFA training step completed with `batch_size=1`,
  `num_workers=0`, local pi05_libero checkpoint and norm stats. Logged values:
  `loss=0.0304`, `grad_norm=1.0341`, `param_norm=1831.5669`.
- Checkpoint: `/root/autodl-tmp/slotvla_project/checkpoints/torfa_runs/torfa_pi05_libero/g3_step1/0`.
- The official LIBERO evaluator now maintains a reset-scoped three-frame deque
  and sends `image_history` to the policy. When history is absent (e.g. an old
  client), TORFA repeats the current frame by its explicit data contract.
- This is a feasibility signal only. No superiority claim is made without a
  matched pi05 baseline pilot and G4 rollout evaluation.

## 2026-07-19: RMS pilot

- RMS normalization was added without parameters to visual/task/carry/relation
  features and the residual projection input. Scale-invariance and finite JIT/
  gradient tests pass.
- Ten real steps at `batch_size=2`, `peak_lr=1e-5` produced losses
  `0.2667, 0.2368, 0.1553, 0.1437, 0.2979, 0.1639, 0.3980, 0.1647, 0.1299,
  0.2689`. No loss explosion occurred; one logged unclipped gradient norm was
  `475.21` at step 7 and was bounded by the configured optimizer clip.
- Checkpoint: `/root/autodl-tmp/slotvla_project/checkpoints/torfa_runs/torfa_pi05_libero/g3_rms10_b2/9`.

## 2026-07-19: literature findings

### Verified facts

- SlotVLA's original Stage 1 supervises boxes, objectness, masks, temporal
  identity, and task relevance; Stage 2 freezes that encoder and trains the
  relation encoder plus an autoregressive LoRA action decoder. It is related in
  structure but not equivalent to TORFA's native pi0.5 flow objective.
- SlotVLA reports 258,991 frames, 1,943,338 boxes, and 895,299 task-relevant
  boxes across 40 LIBERO+ tasks. These are paper statistics, separate from the
  local 1,683-demo canonical split already frozen in the protocol.
- TriRelVLA and Oat-VLA isolate two missing design variables: typed
  object-hand-task relations and a high-resolution gripper channel. TFP,
  HAMLET, muVLA, and MemoryVLA study distinct forms of episode memory. Present
  but Not Remembered shows that decodable history can still contain almost no
  information unique to the past. Sparse2Act studies action-aligned sparse 3D
  pretraining rather than VLA tokenization.
- None of their headline numbers is a matched TORFA result. Backbones, action
  heads, datasets, checkpoint selection, rollout pairing, or statistical tests
  differ; Present but Not Remembered is an open-loop mechanistic audit and
  Sparse2Act is not a VLA.

### Unverified hypotheses

- Typed hand/task relations are justified only if current object-object
  relations learn while contact or cross-task failures persist.
- Event-sensitive episode memory is justified only if matched Long/occlusion
  failures remain after the current TORFA gates; an equal-capacity fixed carry
  is the required control.
- Temporal slots should be called action memory only after a residualized
  unique-history probe and donor-history intervention both succeed.
- Action-aligned 3D is justified only if failure stratification identifies
  depth ambiguity or precise-placement errors.
- These are follow-up hypotheses, not reasons to alter the frozen current run.
