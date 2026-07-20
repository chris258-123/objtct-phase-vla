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

## 2026-07-19: formal Stage 1 100-step gate

### Evidence

- The fresh seed-42 run and both evaluations use Git HEAD
  `ea2371677d7acbd1790d3e10f868c9781a949ed5`. Artifact SHA256 values are
  `bb190542...49f4` (anchor), `44ce9d14...c4dd` (100-step training JSONL),
  `d15242bd...ad92` (candidate evaluation), and `b2841fd2...57a9` (gate).
- Gate v2 evaluated 11 frozen checks: 8 passed and 3 failed. The exact failed
  IDs are `structural_loss`, `mean_giou`, and `mask_dice`; status is `FAIL`
  and promotion eligibility is false.

| Offline quantity | Anchor | Step 100 | Frozen Stage-100 criterion | Result |
|---|---:|---:|---:|---|
| Flow MSE | 0.055942563 | 0.055936971 | none in Stage 1 | measured only |
| Structural loss | 11.038236812 | 9.285610095 | <= 8.22 | FAIL |
| Mean GIoU | -0.189506039 | -0.046522408 | >= 0 | FAIL |
| Box L1 metric | 0.359656870 | 0.141368668 | <= 0.35 | pass |
| Mask Dice metric | 0.079207566 | 0.107638434 | >= 0.15 | FAIL |
| Objectness F1 | 0.577508488 | 0.493453129 | >= 0.40 | pass |
| Top-8 relevance recall | 0.286624204 | 0.837869137 | >= 0.75 | pass |
| Temporal retrieval | 0.127100840 | 0.234907121 | margin >= 0.10 | pass |
| Temporal chance | 0.113092604 | 0.113092604 | used in margin | measured only |
| Retrieval margin | 0.014008236 | 0.121814517 | >= 0.10 | pass |
| ID-switch rate | 0.858359133 | 0.630362671 | none at Stage 100 | measured only |

| Offline loss | Anchor | Step 100 | Relative change |
|---|---:|---:|---:|
| Box L1 | 0.358223619 | 0.140812468 | -60.69% |
| Box GIoU | 1.184396472 | 1.041670967 | -12.05% |
| Objectness | 0.798964938 | 0.620694414 | -22.31% |
| Mask BCE | 0.210634735 | 0.224236445 | +6.46% |
| Mask Dice | 0.920232513 | 0.892532423 | -3.01% |
| Tracking | 4.188395754 | 4.151397657 | -0.88% |
| Relevance | 0.760097732 | 0.609344853 | -19.83% |
| Weighted structural | 11.038236812 | 9.285610095 | -15.88% |

- Six of seven component losses improved; mask BCE worsened by 6.46%, below
  the frozen 10% no-worse limit. Residual RMS remained exactly zero and
  structured RMS mean remained 0.999999528 at anchor and Step 100.
- Across 100 raw training records, structural/total loss moved from 11.098704
  to 9.308593 (range 9.028158..11.149843). Gradient norm moved from 39.319504
  to 25.821896 (range 12.079797..48.094868); first-20 median was 34.842413,
  last-20 median was 26.166630, and last-20 p95 was 42.114927. Both frozen
  gradient checks passed. Flow loss and residual RMS were exactly zero, as
  required by Stage 1.
- Structural loss exceeded its threshold by 12.96%, outside the frozen 10%
  extension window. Therefore extension, the 1,000-step run, and Stage 2 are
  NO-GO. Thresholds were not changed after observing the result.

### Mechanism inference

- The joint pattern is consistent with learning coarse localization, task
  relevance, and adjacent-frame retrieval faster than overlap quality and mask
  quality: box L1, relevance recall, and retrieval margin passed while mean
  GIoU and mask Dice failed. This is an interpretation of correlated metrics,
  not a causal identification of the failure mechanism.
- Passing gradient criteria, bounded observed gradients, invariant structured
  RMS, and exact zero residual make gross numerical divergence less consistent
  with this run than insufficient structural learning. They do not distinguish
  architecture, supervision, optimization schedule, or data quality as causes.
- Objectness F1 decreased from its anchor while remaining above threshold, and
  ID-switch rate remained 0.630 despite improving. Assignment/identity quality
  is therefore a plausible residual weakness, but ID-switch had no Stage-100
  promotion threshold and this run cannot establish that it caused the gate
  failure.
- Nearly unchanged flow MSE is expected because Stage 1 flow weight is zero.
  It is not evidence about action quality. No matched baseline or rollout was
  run, so no pi0.5 superiority claim is supported.

## 2026-07-20: SIF v1 paired Stage-100 preregistration

### Frozen method

- SIF uses one per-patch 17-way categorical field (`background + K=16`) as
  the sole source for masks, stable noisy-OR presence, differentiable tight
  boxes, two-view mass-normalized pools, and a causal identity descriptor.
- The identity MLP receives only the field pool, two-view boxes, and past-only
  box deltas. Background is initialized by an all-zero query plus trainable
  `ln(256)` bias and is excluded from carry, selection, and relations.
- Production partial labels do not inherit the audit partition's orphan-to-
  background convention. Same-ID assigned positives map to object channels;
  orphan/unassigned positives and missing-mask box regions are ignored; only
  remaining zero-ID pixels are background.
- SIF optimization has exactly seven losses: box L1, box GIoU, presence BCE,
  categorical field CE, matched field Dice, identity InfoNCE, and relevance
  BCE. Binary mask BCE is allowed only inside SIF's pairwise Hungarian cost.

### Frozen comparison

- `legacy_v1` and `sif_v1` are fresh seed-42 100-step arms. Their declared
  common `torfa` parameter records must match exactly in path, shape, dtype,
  value, SHA256, and counts before either anchor is measured.
- Legacy remains the complete unmodified current TORFA method. SIF alone uses
  availability-rescaled 5/2/1/1 matching, so this is a frozen method-bundle
  comparison rather than an architecture-only ablation.
- Absolute SIF checks retain the previous 64-batch/global-micro estimands.
  Paired effects are separate 40-task-equal macro estimands with 10,000
  suite/task/demo/window hierarchical paired bootstrap replicates.
- Passing requires every validity prerequisite, all 12 absolute SIF checks,
  both GIoU/Dice co-primary superiority intervals, and all five
  non-inferiority intervals. Any failed strict-boundary equality fails.
- The complete definition and immutable evidence lifecycle are in
  `protocol/sif_v1_preregistration.md`. No implementation, training result,
  action improvement, or superiority claim exists at preregistration time.

## 2026-07-20: SIF v1 production implementation review

- Native `legacy_v1` and `sif_v1` pi0.5 variants, categorical-field losses,
  strict checkpoint loading, canonical common-parameter merge, LIBERO+ domain
  validity, host sample metadata, and the paired Stage-1 configs are now
  implemented as production code.
- Round-2 review returned GO with zero remaining P0, P1, or P2 findings.
  The focused suite passed 49 tests; Ruff and `git diff --check` passed.
- Fresh-process GPU initialization peaked at 7,313,567,232 bytes for legacy
  and 7,320,478,976 bytes for SIF, an increment of 6,911,744 bytes. The 30
  common leaves matched at SHA256 `4a069a1f...d895901`; the 51 non-TORFA
  leaves matched at SHA256 `4f5912e3...eb9bab53f`.
- This is implementation evidence only. Neither arm has been trained or
  evaluated under the paired Stage-100 protocol, and no pi0.5 superiority or
  action-quality conclusion is available.
