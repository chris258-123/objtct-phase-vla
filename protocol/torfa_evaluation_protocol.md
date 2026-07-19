# TORFA Split, Promotion, And Evaluation Protocol

Date: 2026-07-19

This protocol is preregistered before Stage 1 continuation, Stage 2 training,
offline checkpoint measurement, or rollout comparison. Its gates may falsify
the TORFA hypothesis and must not be relaxed after observing results.

## Canonical Data And Split

- Global seed: `42` for initialization, data order, offline flow noise/time,
  split construction, and statistical resampling.
- Canonical index command:
  `uv run scripts/index_libero_plus.py --root /root/autodl-tmp/slotvla_project/datasets/libero-plus --output assets/libero_plus/index.json --action-horizon 10 --history-frames 3 --max-objects 32 --stride 1`.
- The manifest records index-file SHA256, source fingerprint, action horizon,
  history length, object capacity, stride, seed, and its own canonical SHA256.
  The old index header with `max_objects=8` is replaced, not overridden. The
  canonical dataset and config both use 32 annotation objects.
- The 40 task shards contain 1,683 raw demos. All 1,683 have at least 10
  action frames; zero demos are action-horizon filtered. Per-task counts vary
  from 16 to 50 because that is the source data, not because of filtering.

The split unit is a complete demo within each `(suite, task)` stratum. Sort
eligible demos by ascending SHA256 hex digest of the UTF-8 bytes
`"42\0{suite}\0{task}\0{demo}"`. Hold out
`max(1, ceil(0.10*n_demos))` demos and train on the remainder. This yields
1,496 train demos / 242,058 train windows and 187 validation demos / 30,078
validation windows. Train and validation demo keys must have zero intersection.

`evaluation` is a fixed 512-window canonical subset of validation. Each task
gets 12 windows; the 32 tasks with smallest
`SHA256("42\0quota\0{suite}\0{task}")` get one additional window. Within each
task, order held-out demos by their split hash, order each demo's frames by
`SHA256("42\0evaluation\0{sample_id}")`, then select round-robin across demos
until the task quota is full. This prevents long demos from dominating. The
manifest materializes train/validation demo keys, per-task raw/eligible/split
counts, the 512 ordered sample IDs, and evaluation/manifest fingerprints. It
does not duplicate all 272,136 frame IDs.

## Offline Measurement Contract

Evaluation consumes the 512 IDs in manifest order as exactly 64 batches of 8.
For canonical ordinal `i`, derive `key_i=fold_in(PRNGKey(42), i)`, split it into
noise/time keys, draw standard-normal action noise, and draw
`Beta(1.5,1)*0.999+0.001` time. Both are explicit model inputs. Every checkpoint
therefore sees identical per-window flow targets. JSON output contains each
window's pure flow MSE before any `0.05 * structural_loss` addition.

The seven structural loss scalars and weighted structural loss keep their
training formulas. Their reported evaluation values are the simple means of 64
batch scalars. Metrics use the following fixed global-micro aggregation over
all 512 windows:

- One exact window-shared Hungarian assignment, aggregated over all three
  frames and two views, supplies the seven losses and all non-tracking metrics.
- Box L1 is mean absolute `xywh` error over `matched_view_valid` elements. Mean
  GIoU sums aligned GIoU over the same elements and divides by their count.
- Mask Dice uses `(2*intersection+1)/(prediction_sum+target_sum+1)` and includes
  only visible shared matches with `object_mask_valid`; sums and counts are
  accumulated before division.
- Objectness uses `sigmoid(logit)>=0.5`, target `matched_view_valid`, and one
  global `2TP/(2TP+FP+FN)` over every frame/view/prediction.
- Top-8 relevance recall denominator is the count of shared-matched predicted
  slots whose target is visible and relevant in any frame/view of its window.
  The numerator counts those slots selected by `active_indices`; numerator and
  denominator are accumulated before division.
- Tracking metrics use separate per-frame Hungarian assignments whose costs
  aggregate that frame's visible views. Loss matching remains window-shared.
  For both directions of every adjacent-frame pair, each valid matched slot
  queries cosine-nearest valid matched slots only in the other frame of the
  same window. Retrieval is nearest-neighbor GT-ID accuracy over queries whose
  ID exists in the gallery. Chance is, per eligible query, the number of valid
  gallery slots with the correct ID divided by gallery size, then globally
  averaged. ID-switch rate is the fraction of GT IDs matched in both adjacent
  frames whose independently matched prediction-slot index changes.

Framewise Hungarian, retrieval, F1, recall, and metric totals are evaluation
only. Training computes only the existing shared assignment, seven losses, and
RMS diagnostics.

## Evidence Provenance Contract

Formal Stage 1 artifacts use training evidence schema
`openpi.stage1-training-evidence-v2`, evaluation document version `3`, and gate
result schema `openpi.stage1-gate-result-v2`. No older schema is accepted. The
training run record contains a canonical typed serialization of every one of
the 27 resolved `TrainConfig` dataclass fields and its SHA256. The gate rebuilds
the frozen config and permits only `exp_name`, `checkpoint_base_dir`, and
`evidence_path` to vary as output locators. Gate-specific `num_train_steps` and
`save_interval` must equal 100 or 1,000. Seed, batch size, workers, logging,
checkpoint retention, FSDP, overwrite/resume/W&B flags, data split, model,
data, loader, freeze filter, LR schedule, optimizer, and EMA are all bound.

The evidence-producing worktree must have exactly one dirty path, `uv.lock`,
whose raw bytes have SHA256
`4f70e5e921c973ca3160c769fce446ebe9ddd3d5497bc0bcfe7978fa74ac246c`.
Training and evaluation reject any other path or content before creating an
artifact. Every artifact records that path/hash mapping and the Git HEAD. The
canonical `norm_stats.json` SHA256 is
`b3a44bb2810436fb62917decaea58bd4d9110255df527dea21e8fd40c960bd84`.

The official seed-42 initialization is frozen by three independent canonical
parameter fingerprints:

- trainable: SHA256
  `1e605939e03558e15f28f4a210dc4e2d6f2f7634390197414efbfc6fa6d36e94`,
  19 leaves, 25,235,468 elements, 100,941,872 bytes;
- frozen: SHA256
  `73f4d57ea6d00f130197c5e4fa113f9c50b691f9e397c5c0283efa13918efd35`,
  66 leaves, 3,387,031,312 elements, 6,774,062,624 bytes;
- full: SHA256
  `aed89724abec7be93d9c4dc6b0a4b8d054ba0c0eb0e08fccb578ca8666991728`,
  85 leaves, 3,412,266,780 elements, 6,875,004,496 bytes.

Evaluation v3 records all 512 per-window flow MSE values and all 64 raw batch
values for each of the seven component losses and weighted structural loss.
The gate recomputes flow and loss means, RMS means/maxima, and every structural
metric from the complete raw totals. It rejects negative flow/loss/RMS values,
non-integral or negative event counts, and totals outside their physical
domains before applying promotion thresholds.

The 100-step and 1,000-step runs, anchor evaluation, and all reference
artifacts must use the same Git HEAD and frozen identities. A 1,000-step gate
must hash-bind the exact 100-step training evidence, evaluation, and
promotion-eligible gate result, then independently rerun the complete Stage
100 checks. Initial training evidence, evaluation, and gate-result files are
written outside the repository and are archived only after gating without
changing their bytes. The formal seed-42 100-step run at Git HEAD `ea23716`
completed on 2026-07-19. Gate v2 returned `FAIL` for `structural_loss`
(9.285610095 > 8.22), `mean_giou` (-0.046522408 < 0), and `mask_dice`
(0.107638434 < 0.15); the exact gate artifact SHA256 is
`b2841fd296bca391e5593d484f5f6d999680751b54e31bc5e83670b63c5e57a9`.
All thresholds remain frozen. This is a NO-GO for extension, the 1,000-step
run, and Stage 2; none of those runs was launched.

## Stage 1 Promotion

The untrained anchor exactly reproduces `train.py`: split `key(42)` into
`train_rng, init_rng`, split `init_rng` into the discarded key and `model_rng`,
create the model from `model_rng`, apply the Stage 1 freeze dtypes, then strictly
merge official `pi05_libero` partial parameters. Spatial image augmentation is
disabled because annotation geometry is not transformed.

The 100-step and 1,000-step checks are separate fresh seed-42 runs from this
same anchor. The first 100 steps of the 1,000-step run must reproduce the
100-step run. Runs never resume because OpenPI checkpoints do not preserve data
sampler state. If extension is permitted, it is another fresh `N`-step run.

At 100 steps, all values must be finite and:

- structural loss is at most `8.22`;
- at least five of seven component losses improve from the untrained anchor,
  and none worsens by more than 10%;
- mean GIoU is at least `0`, box L1 at most `0.35`, mask Dice at least `0.15`,
  objectness F1 at least `0.40`, and Top-8 relevance recall at least `0.75`;
- temporal retrieval is at least chance plus `0.10`;
- last-20 training gradient median is below first-20 median and last-20 p95 is
  below `50`.

At 1,000 steps, structural loss is at most `3.0`; mean GIoU is above `0.50`,
box L1 below `0.10`, mask Dice above `0.60`, objectness F1 above `0.80`, Top-8
recall above `0.95`, retrieval above `0.80`, and ID-switch below `0.10`.
Structured-token RMS must lie in `[0.95,1.05]` and Stage 1 residual RMS must be
exactly zero.

Failure stops promotion. Extension is allowed only when every failed scalar is
within 10% of threshold and all failed metrics improve over the final 200
steps. Offline 100/1,000-step results are promotion tests, never a choice among
checkpoints.

## Matched Training Arms

Stage 2 TORFA starts from the single promoted Stage 1 anchor. Matched flow-only
is a native `torfa=False` tree initialized from official local `pi05_libero`
parameters. Both use seed 42, identical train demos/order, batch size 8, 30,000
action-optimization steps, AdamW clipping 1.0, 500-step warmup, `1e-5` peak,
`1e-6` decay, and the exact shared action-expert/input/output/time-MLP leaves.
SigLIP and the language backbone are frozen. Spatial augmentation is false in
Stage 1, Stage 2, and matched flow-only, so image/label geometry and the two
training arms are aligned. Official configurations retain their default true
augmentation behavior.

Stage 1 does not update action leaves, so both Stage 2 arms receive the same
number of action-optimization steps. TORFA's extra structural compute and
annotations remain method cost; conclusions must not call the comparison
"architecture-only" or equal total compute.

For each Stage 2 arm, 100-step and 1,000-step pilots and the final 30,000-step
run are separate fresh runs from the arm's fixed initialization. Pilots never
resume into or select the final run. Only the final step-30,000 checkpoint is
eligible for rollout comparison; no intermediate checkpoint selection is
allowed.

## Rollout Gate

Freeze three arms: released/official `pi05_libero` without further training,
the matched flow-only final-30k checkpoint, and the TORFA final-30k checkpoint.
Run all 40 tasks with 50 paired trials per task. Trial index `0..49` is the
canonical initial-state ID. Use environment seed 7, replan interval 5, sampler
steps 10, history length 3, and the existing suite-specific maximum episode
steps. All arms use the identical ordered `(suite, task, initial_state_id)` set.

Write one JSONL record before aggregation with arm, checkpoint, git commit,
manifest fingerprint, suite, task, initial-state ID, environment seed, replan
interval, sampler steps, history length, success, and episode length.

The primary aggregate is the equal-weight macro mean of 40 task success rates.
For each comparator, run 10,000 seed-42 task-stratified paired bootstrap
replicates: within each task resample its 50 matched initial-state pairs, compute
the paired difference, then average the 40 task differences equally. Also run a
two-sided exact McNemar test on paired successes for each comparator.

Superiority requires every condition:

- TORFA macro success is strictly above `96.85%`;
- the paired 95% CI lower bound is above zero against both frozen official and
  matched flow-only, and both exact McNemar p-values are below `0.05`;
- in every suite, TORFA success is no more than 2 percentage points below
  either comparator.

Any failed condition, changed rollout set, intermediate-checkpoint choice, or
offline-only result leaves G4 unresolved.
