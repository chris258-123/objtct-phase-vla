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
- Revised TORFA allocation: `Kperc=16`, `Kact=8`, `R=8`, `H=3`; the selected
  action slots and relation tokens form a fixed 16-token structured
  representation.

## 2026-07-19 - G0-G2 execution

- G0: explicit trusted LIBERO `torch.load(weights_only=False)` committed in
  submodule `20c832033018bb4f33b4b26794a1707938aba375`; websocket client uses
  `open_timeout=60`, `ping_interval=None`, `ping_timeout=None` and
  `close_timeout=60` (parent commit `8cb3281a193563901c208402afbf26e93068e63a`).
- G1: index command:
  `uv run scripts/index_libero_plus.py --root /root/autodl-tmp/slotvla_project/datasets/libero-plus --output assets/libero_plus/index.json --action-horizon 10 --history-frames 3 --max-objects 8`.
  Result: 272,136 entries, fingerprint `d9c4bf...df67`.
- G2: `pytest -q src/openpi/training/libero_plus_test.py src/openpi/models/torfa_test.py` -> 2 passed; official `src/openpi/models/pi0_test.py -m 'not manual'` -> 4 passed.
- G2 checkpoint command restored local `checkpoints/pi05_libero/params` and
  passed full tree/shape/dtype equality with 18 initialized TORFA leaves.
- G2 numerical smoke: eager/JIT pi0.5 TORFA flow loss finite; standalone
  TORFA JIT and `nnx.value_and_grad` finite. Full model all-parameter backward
  exceeded available GPU memory, so no claim is made for that path.
- Loader throughput: batch-size-8 transformed sample did not complete within
  180 seconds; process was terminated and recorded as an open risk.

## 2026-07-19 - G3 pilot and evaluator history

- Command:
  `XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=src uv run scripts/train.py torfa_pi05_libero --exp-name=g3_step1 --checkpoint-base-dir=/root/autodl-tmp/slotvla_project/checkpoints/torfa_runs --overwrite --no-wandb-enabled --batch-size=1 --num-workers=0 --num-train-steps=1 --save-interval=1 --log-interval=1`.
- Result: one real-data step, `loss=0.0304`, `grad_norm=1.0341`, checkpoint
  `.../g3_step1/0`; no baseline comparison yet.
- Evaluator commit `a08ce742a5240b180165e93cc8a4700bcb72ed72` adds a reset-scoped
  three-frame deque to `examples/libero/main.py`; the baseline model ignores
  the optional field.

## 2026-07-19 - RMS pilot

- Commit `126b207f42a226f38f8e4ed0e5ad7a11d03568a7` added parameter-free RMS
  normalization and a scale-invariance test after the first pilot showed
  structured norm `708608` and loss divergence.
- Command used: `... scripts/train.py torfa_pi05_libero --exp-name=g3_rms10_b2 --batch-size=2 --num-workers=0 --num-train-steps=10 --lr-schedule.peak-lr=1e-5 --lr-schedule.decay-lr=1e-6`.
- Result: finite 10-step run, no loss explosion; gradient spike and matched
  baseline comparison remain open.

## 2026-07-19 - split and evaluation preregistration

- Global experiment seed is 42. Demo membership is hashed independently per
  `(suite, task)`; held-out count is `max(1, ceil(0.10*n_eligible))` because the
  actual 40-task corpus contains a variable number of index-eligible demos.
- Training uses only train demos. Validation uses every held-out-demo window;
  evaluation is a fixed 512-window stratified canonical subset of validation.
- Stage 1 promotion thresholds are frozen at 100 and 1,000 steps. Failure can
  falsify the structural-learning hypothesis; thresholds cannot be revised
  after measurement.
- Stage 2 TORFA is compared with a native `torfa=False` flow-only continuation
  under matched seed, data/order, batch, learning-rate schedule, shared action
  leaves, and step count.
- Rollouts must be persisted per episode as JSONL. G4 requires TORFA aggregate
  success above 96.85% and a positive lower bound of the paired 95% confidence
  interval against flow-only.

## 2026-07-19 - evaluation protocol P0 closure

- Corrected the data fact: all 1,683 source demos are index-eligible; per-task
  source counts themselves vary from 16 to 50. Frozen split totals are 1,496
  train demos / 242,058 windows and 187 validation demos / 30,078 windows.
- Canonical index is rebuilt with max objects 32 and explicit stride 1. The
  512 evaluation windows are selected with per-task held-out-demo round-robin.
- Offline evaluation is 64 ordered batches of 8 with ordinal-derived explicit
  noise/time. Losses average batch scalars; metrics aggregate global counts.
- Tracking metrics use independent per-frame Hungarian assignments and
  same-window adjacent-frame galleries; training keeps only shared matching.
- Stage runs are fresh from fixed initializations. Pilots are promotion/smoke
  evidence only; rollout uses final step 30,000 checkpoints.
- Rollout is frozen to three arms, 50 initial states per task, environment seed
  7, replan 5, sampler 10, history 3, hierarchical paired bootstrap, exact
  McNemar tests, dual-comparator confidence bounds, and a 2-point suite guard.

## 2026-07-19 - canonical split materialization

- Rebuilt the ignored canonical index with action horizon 10, history 3,
  max objects 32, and stride 1. It contains 272,136 windows, retains source
  fingerprint `d9c4bfaa...df67`, and has file SHA256 `1aeed04a...b0698`.
- Generated tracked manifest
  `protocol/manifests/libero_plus_seed42.json`: 40 tasks, 1,496 train demos /
  242,058 windows, 187 validation demos / 30,078 windows, and 512 evaluation
  windows. Raw and eligible demos both equal 1,683; short-demo count is zero.
- Manifest fingerprint is `fa91f0cf...a10f`; ordered evaluation fingerprint is
  `d5acbfca...9c73`. Quotas are 13 windows for 32 tasks and 12 for 8 tasks.

## 2026-07-19 - primary-source literature audit

- Read the complete SlotVLA v3 paper, not only its abstract:
  https://arxiv.org/abs/2511.06754v3. Recorded its Stage-1 supervised slot/
  filter losses, frozen-Stage-1 Stage-2 action training, Table-I LIBERO+
  statistics, training/evaluation setup, and stated coverage/supervision/
  relation-grounding limits in `literature/slotvla.md`.
- Checked primary records for TriRelVLA, Oat-VLA, TFP, HAMLET, muVLA,
  MemoryVLA, Present but Not Remembered, and Sparse2Act. Detailed source facts,
  repository status, and non-comparability boundaries are recorded in
  `literature/related_methods.md`.
- Resolved a naming collision: TFP's `LIBERO-plus` means a visual-perturbation
  robustness benchmark, whereas SlotVLA's `LIBERO+` is an annotation-enriched
  dataset. Their numerical results are not interchangeable.
- No external paper number was promoted into TORFA evidence. The frozen split,
  Stage-1 gates, fixed-step checkpoints, and paired rollout statistics remain
  unchanged.

## 2026-07-19 - auditable Stage 1 evidence contract

- Commit `5628f877632e3384e9d71129d6757b202df5a2cf` closed the evaluator's
  preregistered P0 gaps. Commit `34549ebf9c24accc48b617550aa5cba79e4b83b8`
  added the append-only Stage 1 evidence/gate chain. Commit
  `3c8e2465850446b9ea87f75147151eb42b0bf3d6` records the primary-source
  SlotVLA and related-method audit. Commit
  `ea474e4565612b04617d5095ff0a05bdbb313584` hardened full config, parameter,
  normalization, raw-aggregate, reference-gate, and worktree provenance.
- The frozen schemas are training evidence v2, evaluation v3, and gate result
  v2. The contract binds all resolved `TrainConfig` fields, the sole dirty
  `uv.lock` path and raw SHA256 `4f70e5e...246c`, norm-stats SHA256
  `b3a44bb...bd84`, and the official trainable/frozen/full initialization
  fingerprints.
- Focused verification passed 60 tests: 56 evidence/gate tests and 4 exact
  initialization/evaluation/config tests. Ruff and `git diff --check` passed.
  The independent final reviewer reported GO with no remaining P0/P1 finding.
- These are implementation and verification facts, not model-performance
  evidence. No formal 100-step or 1,000-step Stage 1 training run was launched,
  no matched baseline result exists, and G4 remains pending.

## 2026-07-19 - formal Stage 1 100-step falsification

- A fresh formal seed-42 Stage 1 run completed at Git HEAD
  `ea2371677d7acbd1790d3e10f868c9781a949ed5`. Its external artifacts are:
  `anchor_eval.json` SHA256 `bb190542...49f4`, `stage1_100_train.jsonl`
  SHA256 `44ce9d14...c4dd`, `stage1_100_eval.json` SHA256
  `d15242bd...ad92`, and `stage1_100_gate.json` SHA256
  `b2841fd2...57a9`, all under
  `/root/autodl-tmp/slotvla_project/torfa_results/ea23716/stage1/`.
- Formal gate command:
  `cd /root/autodl-tmp/slotvla_project/openpi && PYTHONPATH=src /root/autodl-tmp/bin/uv run --frozen scripts/check_stage1_gate.py --gate-step 100 --anchor-eval /root/autodl-tmp/slotvla_project/torfa_results/ea23716/stage1/anchor_eval.json --candidate-eval /root/autodl-tmp/slotvla_project/torfa_results/ea23716/stage1/stage1_100_eval.json --training-evidence /root/autodl-tmp/slotvla_project/torfa_results/ea23716/stage1/stage1_100_train.jsonl --output /root/autodl-tmp/slotvla_project/torfa_results/ea23716/stage1/stage1_100_gate.json > /root/autodl-tmp/slotvla_project/torfa_results/ea23716/stage1/stage1_100_gate.log 2>&1`.
- The command returned exit `1`, the expected scientific-failure code. Gate
  status is `FAIL`; failed IDs are `structural_loss` (9.285610095 > 8.22),
  `mean_giou` (-0.046522408 < 0), and `mask_dice` (0.107638434 < 0.15).
  Eight other checks passed.
- Structural loss missed by 12.96%, outside the frozen 10% extension window.
  The result is a NO-GO for extension, the 1,000-step run, and Stage 2. No
  matched baseline or rollout was run, G4 remains pending, and no superiority
  claim is made. Artifact bytes and preregistered thresholds remain unchanged.

## 2026-07-20 - SIF v1 paired Stage-100 preregistration

- Preregistered `protocol/sif_v1_preregistration.md` as a child of
  `5ae13d521b002407abee8ca2186c32d3e11fcb98`, before production SIF code,
  anchors, training, or paired evaluation. The protocol file intentionally
  does not self-record its future commit or blob hash.
- Bound the full-512 evaluation audit (`99011cfc...60226`, source `67d4016`)
  and full-242,058-train capacity audit (`1c5229df...04dd1`, source
  `49b4332`), their sidecars/scripts, canonical data/order fingerprints,
  metainfo files, norm statistics, and the sole dirty `uv.lock` hash.
- Froze the categorical SIF operator, stable float32 noisy-OR/tight box,
  field pooling, causal field-only identity MLP, production ignore precedence,
  SIF-only label-availability-normalized Hungarian cost, unmodified legacy
  assignment/losses, and seven SIF losses.
- Froze exact common-path manifests for fresh `legacy_v1`/`sif_v1` arms,
  paired 100-step settings, exclusive-create evidence schemas, residual/action/
  flow invariants, 12 absolute global-micro checks, and seven paired task-macro
  CI checks using 10,000 deterministic hierarchical bootstrap replicates.
- `ea23716` remains failure motivation and threshold provenance only. It is
  not the fresh control. SIF v1 now awaits implementation; no new training was
  run and no performance claim is available.

## 2026-07-20 - SIF v1 production implementation GO

- Implemented the native categorical SIF adapter and its seven-loss structural
  objective, static common/specific manifests, strict official-checkpoint
  loader, explicit canonical common merge, native pi0.5 variants, LIBERO+
  structural-domain validity, and immutable host batch metadata.
- The round-2 reviewer reported GO with P0=0, P1=0, and P2=0. The final focused
  suite passed 49 tests; Ruff, formatter, and `git diff --check` passed.
- Fresh isolated GPU init smoke recorded legacy peak 7,313,567,232 bytes and
  SIF peak 7,320,478,976 bytes (increment 6,911,744). Common scope identity was
  30 leaves at `4a069a1f...d895901`; non-TORFA identity was 51 leaves at
  `4f5912e3...eb9bab53f`.
- Paired Stage-100 remains pending. No SIF training, paired evaluation, rollout,
  action improvement, or superiority claim has been produced.
