# TORFA Stage Design Protocol

Date: 2026-07-19

This protocol freezes the next implementation stage before code or training
results are accepted. It does not make a performance claim.

## Data Contract

- Preserve up to 32 semantic annotation objects per three-frame, two-view
  window. Objects named in `task_nouns` are ordered first; the verified
  metadata-to-name coverage is exact.
- Return normalized per-view boxes, presence, integer IDs, task relevance,
  RGB history, and lazy instance-segmentation history.
- A box target receives mask supervision only when its metadata object ID has
  at least one pixel in that frame and view (`object_mask_valid`). Empty direct
  ID masks are missing supervision, not negative masks.
- The default perception capacity is `Kperc=16` because the full corpus
  contains at most 11 semantic boxes in one frame. Capacities 24 and 32 remain
  explicit ablations; `Kact=8` action slots and `R=8` relation tokens remain
  fixed.

## Model Contract

- Dense SigLIP tokens from the two real LIBERO views feed competitive Slot
  Attention with three refinement iterations and learned per-slot temporal
  carry. Padded camera tokens never compete for slots.
- Task-conditioned relevance selects eight action slots from all perception
  slots. Forward inference never consumes annotations.
- Eight relation queries first attend the final dense patches, then all 56
  directed action-slot pairs. Pair features include per-view predicted 2D box
  geometry; no contact or depth claim is made.
- The eight selected slots and eight relations remain a fixed 16-token
  structured representation. Every valid dense image token queries these
  structured tokens as key/value. Language tokens, prefix length, attention
  masks, positions, and pi0.5 KV topology remain unchanged.
- The dense-fusion output projection kernel and bias start at zero. Initial
  actions must therefore equal the pi0.5 baseline exactly while preserving a
  first-step gradient for the output projection.
- Feature normalization is standard unit-RMS normalization. A feature RMS of
  `sqrt(D)` is a failed numerical gate.

## Matching And Loss Contract

- Use exact JIT-compatible Hungarian matching once per three-frame window.
  Costs aggregate every visible frame and view, producing one shared object
  assignment for the complete window. Assignment indices are stop-gradient.
- Structural terms are matched box L1 and GIoU, visible/unmatched objectness
  BCE, direct-ID-valid mask BCE and Dice, ID-aware adjacent-frame InfoNCE with
  batch negatives (`tau=0.1`), and matched task-relevance BCE.
- Each term has an independent diagnostic. Structure loss is not gated by the
  action residual.

## Training Stages

- Stage 1 sets flow weight to zero and skips the action-expert forward pass.
  It trains the TORFA perception and prediction path while freezing every
  non-TORFA parameter and the dense residual-fusion path.
- Stage 2 starts from an explicitly supplied Stage 1 checkpoint. It trains
  TORFA, fusion/relation modules, the pi0.5 action expert, action input/output
  projections, and time MLPs while freezing SigLIP and the language backbone.
  It combines flow loss with low-weight structural supervision.

## Frozen Measurement Contract

- Seed, demo-level split, fixed evaluation windows, Stage 1 promotion gates,
  matched flow-only continuation, and final rollout criteria are frozen in
  `torfa_evaluation_protocol.md`.
- The held-out split is defined per task from demos represented in the source
  index. Training and held-out demos never overlap; no short demo is padded to
  satisfy a nominal count.
- Stage 1 gates at 100 and 1,000 steps are preregistered falsification tests.
  Stage 2 cannot begin from a checkpoint that fails promotion.
- The matched vanilla arm is a native `torfa=False` tree loaded from official
  pi0.5 LIBERO weights, not a TORFA tree disabled by a command-line override.
- Stage 1, Stage 2, and matched vanilla all disable training-time spatial
  augmentation because boxes/masks do not share the image transform. Official
  configs retain their existing augmentation default.
- Framewise tracking assignments and all promotion metrics are evaluation-only;
  training retains one shared-window assignment and the seven structural losses.

## Mandatory Gates

- Dataset schema and direct-ID mask-valid tests pass at early frames.
- Hungarian matches known rectangular optima and ignores padded targets under
  JIT.
- Labels cannot change forward outputs; changing labels changes only matching
  and structural losses.
- All structural terms and gradients are finite; active shapes are
  `Kperc=16 -> Kact=8 -> R=8`, and relation attention covers 56 directed pairs.
- Zero-projection TORFA and vanilla pi0.5 actions match exactly for identical
  inputs and noise. Dense fusion affects all valid image-token positions after
  the output projection opens and never affects padded views or language.
- No superiority statement is allowed before matched LIBERO rollout G4.
