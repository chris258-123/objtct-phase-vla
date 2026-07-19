# TORFA Split, Promotion, And Evaluation Protocol

Date: 2026-07-19

This protocol is preregistered before the measurement implementation and before
any Stage 1 continuation, Stage 2 training, or rollout comparison. Its gates may
falsify the TORFA hypothesis and must not be relaxed after observing results.

## Reproducibility Anchor

- Global seed: `42` for model initialization, data order, offline flow noise,
  rollout pairing, and bootstrap resampling.
- Source index: `assets/libero_plus/index.json`, action horizon 10, source
  fingerprint `d9c4bfaa8db82788f98c80108b957c32867654638a32bd126ea774bbffc1df67`.
- Split unit: complete demo within each `(suite, task)` stratum. A demo can
  never contribute windows to both training and held-out data.
- Eligible demos are the demos represented in the source index. Raw demos
  shorter than the action horizon remain recorded as filtered data facts; they
  are not padded or moved across strata.

For each of the 40 `(suite, task)` strata, sort eligible demos by ascending
SHA256 hex digest of the UTF-8 byte sequence
`"42\0{suite}\0{task}\0{demo}"`. Set
`n_validation=max(1, ceil(0.10*n_eligible_demos))`; the first
`n_validation` demos are held out and all remaining demos are training demos.
The manifest records raw, eligible, filtered, train, and validation demo counts
for every stratum, plus the source index fingerprint and seed.

`train` contains every indexed window from training demos. `validation`
contains every indexed window from held-out demos. `evaluation` is a fixed
512-window canonical metric subset of `validation`; training never reads either
held-out split. Each stratum receives 12 evaluation windows, with the remaining
32 windows assigned one each to the 32 strata having the smallest SHA256 digest
of `"42\0quota\0{suite}\0{task}"`. Within a stratum, select the required number
of windows by ascending SHA256 digest of
`"42\0evaluation\0{suite}/{task}/{demo}/{frame}"`. The three split memberships
and selected sample IDs are materialized in a versioned JSON manifest.

## Stage 1 Promotion Gates

All offline metrics use the fixed 512-window `evaluation` subset. The gradient
criteria use training logs. All values must be finite.

At 100 steps:

- weighted structural loss is at most `8.22`;
- at least five of the seven component losses (box L1, box GIoU,
  objectness, mask BCE, mask Dice, tracking, relevance) improve relative to the
  untrained Stage 1 checkpoint, and no component worsens by more than 10%;
- mean GIoU is at least `0`, box L1 is at most `0.35`, valid-mask Dice is at
  least `0.15`, objectness F1 is at least `0.40`, and Top-8 relevance recall is
  at least `0.75`;
- adjacent-frame temporal retrieval is at least the same-batch shuffled-ID
  chance value plus `0.10`;
- the median gradient norm over the last 20 training steps is lower than over
  the first 20, and the last-20 gradient-norm 95th percentile is below `50`.

At 1,000 steps:

- weighted structural loss is at most `3.0`;
- mean GIoU is greater than `0.50`, box L1 is below `0.10`, valid-mask Dice is
  above `0.60`, objectness F1 is above `0.80`, Top-8 relevance recall is above
  `0.95`, adjacent-frame temporal retrieval is above `0.80`, and ID-switch rate
  is below `0.10`;
- structured-token RMS lies in `[0.95, 1.05]` and Stage 1 residual RMS equals
  exactly `0`.

Failure at 100 or 1,000 steps stops promotion. An extension beyond 1,000 steps
is allowed only when every failed scalar is within 10% of its threshold and all
failed metrics continue improving over the final 200 steps. These are promotion
gates, not descriptive targets.

## Matched Flow-Only Control

The Stage 2 comparison consists of:

- TORFA initialized from the promoted Stage 1 checkpoint; and
- a true `torfa=False` pi0.5 model initialized from the official local
  `pi05_libero` checkpoint, trained only with flow loss.

Both arms use seed 42, the same `train` demo membership, deterministic sample
order, batch size 8, 30,000 steps, AdamW gradient clipping at 1.0, and the same
500-step warmup / `1e-5` peak / `1e-6` decay schedule. The vanilla arm trains
the exact intersection of Stage 2's shared action leaves: the action expert,
action input/output projections, and time MLPs. TORFA trains those same shared
leaves plus its native TORFA leaves. SigLIP and the language backbone remain
frozen in both arms. The vanilla model is instantiated with `torfa=False`; a
CLI tree mutation is forbidden because it changes checkpoint/filter semantics.

## Offline Measurement

`scripts/eval_torfa.py` consumes exactly the 512 evaluation records in manifest
order. Per-window flow noise is derived by folding seed 42 with the canonical
window ordinal, so checkpoint comparisons receive identical noise. The output
JSON contains the checkpoint/config/commit/manifest identities, one flow loss
per window, and aggregate structural metrics. Offline metrics select and
diagnose checkpoints; they do not establish LIBERO policy superiority.

## Rollout Gate

Every rollout is written to JSONL before aggregation with at least: model arm,
checkpoint, git commit, split-manifest fingerprint, suite, task, rollout seed,
trial index, success, and episode length. TORFA and flow-only use identical
ordered `(suite, task, seed, trial)` pairs.

The final aggregate is the macro mean across all 40 LIBERO tasks. The paired
95% confidence interval for `TORFA - flow-only` is computed by 10,000 seed-42
bootstrap resamples of matched task/seed/trial records. A superiority claim is
permitted only if TORFA's aggregate success is strictly greater than `96.85%`
and the paired interval's lower bound is strictly greater than zero. Passing
only one condition, changing the rollout set, or reporting only offline flow or
structure metrics leaves G4 unresolved.
