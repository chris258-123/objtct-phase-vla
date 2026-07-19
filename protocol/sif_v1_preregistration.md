# SIF v1 Paired Stage-100 Preregistration

Date: 2026-07-20

This document freezes a paired comparison of a Structured Instance Field (SIF)
against the legacy TORFA structural representation. It is committed
before SIF production code, arm anchors, training, or paired evaluation are
created. Passing this experiment would promote a representation hypothesis for
a separately preregistered action-training experiment; it would not establish
that SIF or TORFA improves pi0.5 manipulation success.

The protocol parent and scientific parent are
`5ae13d521b002407abee8ca2186c32d3e11fcb98`. That parent includes the bounded
literature commit `5ae13d521b002407abee8ca2186c32d3e11fcb98`. The capacity
audit source HEAD `49b433260898ba89533691448b6b64fe71ecb4dc` and evaluation
audit source HEAD `67d4016a0c6aa3309fc14266acdf5be5ba198697` are evidence
identities only; neither is the protocol parent. This file does not contain its
own commit or blob hash. Those identities are computed and reported after the
commit, without changing these bytes.

## Hypothesis And Comparison Boundary

The tested hypothesis is that one background-plus-object categorical spatial
field is a better Stage-1 representation than independent legacy outputs when
both arms retain exactly identical common TORFA parameters and training data.
For each frame and view, SIF uses one `17`-way distribution over background and
`K=16` object channels at every `16x16` patch. Object masks, presence, tight
boxes, mass-normalized pools, and causal identity descriptors must all derive
from that field. An independent learned box or presence head is prohibited in
`sif_v1`.

The bounded primary-source review in `literature/sif_foundations.md` found no
exact match for this five-use shared-source constraint in its fixed corpus. It
does not establish universal priority. SlotVLA motivates object supervision,
identity, relevance, and relation processing, but its independent box MLP,
binary mask decoder, autoregressive action path, and reported rollouts are not
the SIF method or a matched pi0.5 control.

The two arms are fresh and fixed:

- `legacy_v1`: the independent legacy box, objectness, and binary slot-mask
  formulation, re-instantiated under this protocol rather than reusing a prior
  checkpoint;
- `sif_v1`: the categorical SIF formulation defined below.

The failed `ea2371677d7acbd1790d3e10f868c9781a949ed5` run motivates the
thresholds and the representation question only. It is not an anchor, control,
warm start, checkpoint source, or observation in the paired test.
This is a complete frozen-method comparison, not an architecture-only
ablation: SIF's categorical field, derived operators, matching, and losses are
tested as one bundle against the unmodified legacy method.

## Frozen Data And External Evidence

Both arms consume the same canonical LIBERO+ train split and fixed evaluation
windows. Every identity below is mandatory:

| Item | Frozen identity |
| --- | --- |
| Canonical index SHA256 | `1aeed04a1926d8bc3b29e2a181f76594e224a80b4299cb34c75c936ffc2b0698` |
| Index source fingerprint | `d9c4bfaa8db82788f98c80108b957c32867654638a32bd126ea774bbffc1df67` |
| Split manifest SHA256 | `d285b24683760f51b0887afb8870c2c7b6f3578b6387bdd704f6b8fda53d5f78` |
| Split manifest fingerprint | `fa91f0cff76fde4247f2a63a919f731900b4f747e4240128e8a761d7c220a10f` |
| Ordered 512-window evaluation SHA256 | `d5acbfca866ff1d713ce544f044394d3ece63e19db41c45fd28abb924eac9c73` |
| Ordered 242,058-window train SHA256 | `c8aa0d79af93cbc5c66c3318b041e40dfc1ac8d3199a4caea627bdcf368f4dd7` |
| Metadata fingerprint | `c0250318a3eff1b3e1f80c15c96c74bd38436b02bb52567d807b5478f8dcdef2` |
| Norm-statistics SHA256 | `b3a44bb2810436fb62917decaea58bd4d9110255df527dea21e8fd40c960bd84` |
| `datasets/libero-plus/libero_10_oc/metainfo.json` SHA256 | `1c0570b037ce003f6aa7c5960f444a3064e2325f914037466ed8c1baeb1810d1` |
| `datasets/libero-plus/libero_goal_oc/metainfo.json` SHA256 | `4c5390d398e7e6d2fcf9d5ec72170cfb21b4398546c14963f2d22198c72c28c6` |
| `datasets/libero-plus/libero_object_oc/metainfo.json` SHA256 | `4422559ea86069822fc39fb0a5383e5d745b90feddf25f40892bff551a7012a4` |
| `datasets/libero-plus/libero_spatial_oc/metainfo.json` SHA256 | `498aa02452dd69f9139b1b3d9d1f82ba195f0249f5bd5006c2713f26234ffd6e` |

The frozen full-evaluation audit is
`/root/autodl-tmp/slotvla_project/audit_sif_evaluation_data_67d4016.json`,
SHA256 `99011cfc808c6d6642477e6292302c6c6a79f9a506cb6137392aa960c8560226`.
Its JSON sidecar SHA256 is
`9515d52209b76c00361aa3b2e580c4a246086253484a15db5971cc7eb46b4957`,
its script SHA256 is
`c6c7fa02ebeed2ec44ec1782f65fa2832feb5aece101628aa93b09766883569f`,
and its source HEAD is `67d4016a0c6aa3309fc14266acdf5be5ba198697`.

The frozen full-train capacity audit is
`/root/autodl-tmp/slotvla_project/audit_sif_training_capacity_49b4332.json`,
SHA256 `1c5229df9cab60f1c6366104d7c253a545f22edc7a3adcdf1a4951051b304dd1`.
Its JSON sidecar SHA256 is
`0b06d60c13a5575ed8276204abe6556ebedea76fd63f9895e0daf290c1811693`,
its script SHA256 is
`61409fafb457c42627ff9b85ca17c0796c7a3e9012e2292778ad795b2015b2ba`,
and its source HEAD is `49b433260898ba89533691448b6b64fe71ecb4dc`.
It verifies zero `K=16` raw metadata-union overflows and zero `Kact=8` raw
task-relevant-union overflows in all 242,058 train windows.

The superseded `audit_sif_evaluation_data_3d33c7b.json` and
`audit_sif_training_capacity_b0cc5be.json` artifacts must not be accepted.

## Categorical Field

Let `H=3`, `V=2`, `K=16`, field side `S=16`, and feature width `D` be the
pi0.5 prefix width. At refinement step `r`, frame `t`, view `v`, patch `p`,
and object `k`, the object logit is the existing common TORFA projected query
against the common projected patch key, divided by `sqrt(D)`. SIF adds one
trainable projected-space `background_query` and scalar `background_bias`:

```text
object_logit[t,v,p,k] = dot(q_object[t,k], key[t,v,p]) / sqrt(D)
background_logit[t,v,p] =
    dot(background_query, key[t,v,p]) / sqrt(D) + background_bias
field[t,v,p,:] = softmax(
    concat(background_logit[...,None], object_logit), axis=category)
```

`background_query` has shape `[D]` and is initialized to exactly float32 all
zeros. `background_bias` is one float32 scalar initialized to exactly
`ln(256)`. Both are trainable. The categorical field is recomputed at every
one of the three slot refinements. Its mass-normalized object pool is the sole
attention update passed through the common `slot_update_proj`; no background
pool updates a slot. Only the final-refinement field supplies the five exposed
SIF quantities and all structural supervision. Background never enters
temporal carry, Top-8 selection, pair construction, relation tokens, or
residual fusion.

For object probability `P[y,x]`, every derived operator below executes in
float32. Define stable noisy-OR as

```text
noisy_or(a_1,...,a_n) = -expm1(sum_i(log1p(-a_i)))
```

using float32 log-survival accumulation. Per-view presence is noisy-OR over all
`S*S` object probabilities. Column presence is noisy-OR down rows and row
presence is noisy-OR across columns. For column presences `c[x]`, define

```text
first[x] = c[x] * product_{j<x}(1-c[j])
last[x]  = c[x] * product_{j>x}(1-c[j])
left     = sum_x first[x]*(x/S) / sum_x first[x]
right    = sum_x last[x]*((x+1)/S) / sum_x last[x]
```

and apply the same construction to rows for `top` and `bottom`. The box is
top-left normalized `xywh = [left, top, right-left, bottom-top]`. Products are
implemented through the same float32 log-survival/exclusive-prefix operation,
not an ordinary low-precision cumulative product. A zero conditional mass or
non-finite result is an invalid run, not a value to clamp or replace.

For the common value-projected patch feature `value[t,v,p]` in `R^D`, the
field pool is

```text
pool[t,k] = sum_{v,p}(field[t,v,p,k+1] * value[t,v,p])
            / sum_{v,p}(field[t,v,p,k+1])
```

across both views. It has no parameter and produces exactly `D` features.
Presence, box, pool, and the box delta operator contain no learned parameter.

Every downstream consumer uses the raw derived presence probability `p`
without a logit conversion or extra sigmoid. Relevance remains a common-head
logit `r`. For Top-8 selection, define

```text
e[t,v,k] = p[t,v,k] * sigmoid(r[t,v,k])
active[k] = 1 - product_{t,v}(1-e[t,v,k])
```

in float32 and select exactly eight indices with
`jax.lax.top_k(active, 8)`. Presence F1 thresholds raw `p >= 0.5`. For a
directed active-slot pair `(left,right)`, relative geometry is computed only
from the two field-derived boxes. Its frame/view weight is
`p[t,v,left] * p[t,v,right] * ((t+1)/H)` and geometry is the weighted sum over
`t,v` divided by the sum of those weights. No SIF objectness head, implicit
logit, or alternate presence aggregation is allowed.

## Causal Identity Descriptor

For each frame/object, concatenate only:

- the field-derived two-view pooled feature, `D` dimensions;
- the two field-derived `xywh` boxes, `8` dimensions;
- the causal two-view box deltas, `8` dimensions.

At `t=0`, every delta is exactly zero. At later frames it is the current
field-derived box minus the immediately previous field-derived box. Future
frames are never read. Slot state, slot query, slot index, task features,
temporal carry, gold IDs, gold boxes, gold masks, and any future quantity are
prohibited identity inputs.

One MLP is shared across every batch element, frame, view pair, slot, and
window:

```text
Linear(D+16, 256) -> GELU -> Linear(256, 256) -> L2 normalize
```

Its complete module path is `torfa.identity_proj`. Identity InfoNCE and
retrieval metrics use only this normalized descriptor in `sif_v1`.

## Production Partial-Label Contract

The evaluation audit's one-hot operator grouped segmentation orphans with
background to audit partition, geometry, and capacity. That audit convention
is explicitly prohibited for production targets. First establish the complete
frame/view domain as valid: the frame is not padding, the view is valid, and
its segmentation is present, finite, integral, nonnegative, and spatially
aligned. If any precondition fails, the complete frame/view is `IGNORE` and no
pixel rule below is evaluated. Inside a valid domain, production assigns every
source pixel using this precedence:

1. a positive segmentation ID that is the same ID as a Hungarian-assigned
   metadata object is assigned to that predicted object's field channel;
2. an orphan positive ID or any positive ID without an assigned object is
   `IGNORE`;
3. the half-open box region of a metadata object whose mask is missing in that
   frame/view is `IGNORE`; source pixel centers determine membership in
   top-left normalized `[x,x+w) x [y,y+h)`;
4. only a segmentation ID of zero that remains after the preceding rules is
   assigned to background.

Within a valid domain, Rule 1 wins over every later pixel rule and Rules 2 and
3 win over background. Domain validity always precedes and overrides all four
pixel rules. There is no name-based or order-based fallback for object
identity.

At source resolution, let `known` be one for non-ignored pixels and let
`onehot` have 17 categories. Independently resize `known*onehot` and `known`
to `16x16` using bilinear/linear interpolation with `align_corners=false` and
`antialias=true`. For patch `p` with resized validity `w[p] > 0`, the soft
categorical target is `resize(known*onehot)[:,p] / w[p]`. A patch with zero
validity is ignored. Categorical field cross-entropy is continuously weighted
by `w[p]` and divided by total validity mass. It is the only SIF mask
cross-entropy optimization loss. A binary mask BCE must not be added to the
seven SIF optimizer losses.

Matched field Dice uses an assigned object channel only when that target has
positive valid mask mass. The target is the corresponding soft object channel
from the same resized known/one-hot construction. Missing or zero-mass masks
do not contribute Dice.

## Window-Shared Hungarian Assignment

Each arm uses its own frozen window-shared assignment in optimization and
offline evaluation. `legacy_v1` is the unmodified current TORFA method: for
each predicted/target pair, it sums absolute `xywh` error across four
coordinates, adds `1-GIoU`, averages `L1 + (1-GIoU)` over the target's valid
frames/views, masks padded targets, and runs the existing exact Hungarian
implementation. Its binary slot losses and evaluation assignments are not
replaced by the SIF formulation.

Only `sif_v1` uses the availability-rescaled cost below. For each predicted
object `k` and non-padding target `j`, define independent availability
indicators `I_L1`, `I_G`, `I_BCE`, and `I_Dice`.
Each barred term below is a float32 mean over only its own valid frame/view,
coordinate, or patch domain:

- `L1bar`: top-left `xywh` absolute error; available with at least one valid
  target box;
- `GIoUbar`: aligned generalized IoU; available with at least one valid target
  box of positive extent;
- `BCEpairbar`: binary BCE between this one object channel and target `j`'s
  pre-assignment foreground support; available when known mask weight is
  positive;
- `Dicebar`: field Dice; available only when positive target mask mass exists.

Let

```text
denominator = 5*I_L1 + 2*I_G + I_BCE + I_Dice
pair_cost = 9 * (
    5*I_L1*L1bar
    + 2*I_G*(1-GIoUbar)
    + I_BCE*BCEpairbar
    + I_Dice*(1-Dicebar)
) / denominator
```

The pre-assignment target for `BCEpairbar` is independent of a predicted slot:
same-ID positive pixels are positive; every other positive segmentation ID is
ignored; zero-ID pixels inside the union of all missing-mask metadata boxes are
ignored; and remaining zero-ID pixels are negative. Box membership uses source
pixel centers and half-open top-left `xywh`. Resize `known*target` and `known`
separately with the same bilinear `16x16`, `align_corners=false`,
`antialias=true` contract, divide where resized known weight is positive, and
weight BCE continuously by that known mass.

The factor `9` preserves the full-cost scale when labels are partial. A
missing positive mask may therefore have `I_BCE=1` and `I_Dice=0`. A
non-padding target with zero denominator is a hard data error. Padding is
removed by the target-valid mask before assignment. Every cost and assignment
input must be finite float32, and returned assignment indices are
stop-gradient. `BCEpairbar` is legal only as this pairwise matching cost; it is
not an SIF optimization loss.

SIF evaluation additionally computes an independent assignment for each
frame. It uses the identical SIF indicators, barred terms, target construction,
weights `5,2,1,1`, denominator, factor `9`, padding rule, float32 finite rule,
and stop-gradient rule above, restricted to that frame's two views. A
non-padding frame target with zero restricted denominator is a hard data error.
Legacy evaluation retains its current independent frame assignment: sum
four-coordinate box L1 plus `1-GIoU`, averaged only across that frame's valid
views, with padded targets masked. Frame assignments are evaluation-only and
supply each arm's retrieval and ID-switch sufficient statistics; optimizer
assignment remains window-shared.

## Seven Stage-1 Losses

The SIF Stage-1 scalar has exactly seven terms:

```text
structural_loss =
    5*box_l1
    + 2*box_giou
    + 1*presence_bce
    + 1*field_ce
    + 1*field_dice
    + 1*identity_infonce
    + 1*relevance_bce
```

Box and relevance targets use the shared assignment. Presence is the stable
noisy-OR derived from the object field and uses the assigned per-view box
visibility target. With raw derived probability `p` and visibility target `y`,
SIF presence BCE is the float32 mean of
`-y*log(p) - (1-y)*log1p(-p)` over every frame, view, and object channel; it
does not convert `p` to a logit or apply another sigmoid. A non-finite term is
handled by the frozen failure rule.

Identity InfoNCE uses exactly four directions: `0->1`, `1->0`, `1->2`, and
`2->1`. In each direction, every valid object descriptor in the destination
frame across the full batch is a candidate. A candidate is positive only when
it has the same GT ID in the same window as the anchor; all other valid
candidates are negatives, including the same numeric ID or channel index in a
different window. With temperature `0.1`, each eligible anchor loss is the
log-sum-exp over all destination candidates minus the log-sum-exp over its
positives. Average only anchors having at least one positive, then average the
four directional means with equal weight. Every direction must contain an
eligible anchor or the evidence is invalid. Legacy retains its corresponding seven losses: box L1,
box GIoU, objectness BCE, binary mask BCE, mask Dice, slot tracking InfoNCE,
and relevance BCE, with the same weights `5,2,1,1,1,1,1`. Component-relative
absolute gates compare `sif_v1` only with its own SIF anchor; unlike quantities
across the two formulations are never called equal losses.

## Common-Parameter Identity

The adapter root is exactly `torfa` in both arms. A parameter is selected only
when its path is the exact direct parameter suffix or a descendant of an exact
module suffix. The ordered common suffixes are:

```text
slot_queries
relation_queries
task_query
key_proj
value_proj
slot_query_proj
slot_update_proj
carry_proj
relation_proj
geometry_proj
relation_query
fusion_query
fusion_key
fusion_value
residual_proj
relevance_head
```

The ordered legacy-specific suffixes are `box_head` and `objectness_head`.
The ordered SIF-specific suffixes are `background_query`, `background_bias`,
and `identity_proj`.

The manifest schema is `openpi.sif-v1-common-path-manifest-v1`, with
`root="torfa"`, the three ordered suffix arrays, and a
`canonical_json_sha256`. That digest is SHA256 over UTF-8 canonical JSON with
the `canonical_json_sha256` member omitted; canonical JSON sorts object keys,
uses no insignificant whitespace, and preserves array order. Parameter arrays
use the existing `openpi.trainable-params-v1` canonical
path/dtype/shape/raw-payload encoding.
The exact scopes are `sif_v1_adapter_common`,
`sif_v1_adapter_legacy_specific`, and `sif_v1_adapter_sif_specific`.

Runtime set intersection, regex expansion, missing paths, empty scopes,
aliases, and paths matching more than one suffix are prohibited. Before either
anchor is evaluated, the two common scopes must have identical ordered
path/shape/dtype/value records and identical SHA256, leaf count, element count,
and byte count. Arm-specific scopes are recorded but are not compared across
arms. Branch-specific construction or module insertion must not advance or
otherwise change common or downstream pi0.5 initialization. Any failure of
these identities makes the run invalid.

For each arm, the union of the common scope and that arm's applicable specific
scope must equal the complete set of parameter paths below root `torfa`. Every
`torfa` parameter has exact-one membership in that union. An undeclared,
unmatched, multiply matched, or inapplicable arm-specific `torfa` parameter is
invalid; there is no residual catch-all scope.

For each arm at anchor and Step 100, evidence also records canonical
`openpi.trainable-params-v1` arrays and SHA/count summaries for the full,
trainable, and frozen model scopes. At anchor, every non-`torfa` official
pi0.5 parameter must have an identical ordered path/shape/dtype/value record
between arms. At Step 100, every frozen record must remain bitwise identical to
its own anchor, and all non-`torfa` official records must remain identical
between arms. These full-model identities are mandatory in addition to, not a
replacement for, exact adapter-common identity.

The Stage-1 trainable common suffixes are exactly `slot_queries`, `task_query`,
`key_proj`, `value_proj`, `slot_query_proj`, `slot_update_proj`, `carry_proj`,
and `relevance_head`. Add the appropriate complete arm-specific scope. All
other TORFA paths, SigLIP, language/action backbones, action input/output
projections, time MLPs, and residual fusion are frozen.

## Fresh Paired Training

Each arm is a separate fresh seed-42 run from official local
`pi05_libero` parameters. Neither arm resumes, restores TORFA parameters, uses
`ea23716`, or consumes the other arm's checkpoint. The official partial load
must leave only the declared TORFA paths at their audited initialization.

Both arms use the same resolved Stage-1 settings: batch size `8`, workers `2`,
100 steps, log interval `1`, save interval `100`, no EMA, no W&B, no resume,
no overwrite, no spatial augmentation, AdamW `b1=0.9`, `b2=0.95`,
`eps=1e-8`, weight decay `1e-10`, unclipped-gradient reporting followed by
global-norm clipping at `1.0`, and cosine schedule with 500-step warmup,
`1e-4` peak, 10,000-step decay, and `1e-5` decay LR. Flow weight is exactly
zero and structural weight exactly one.

Both arms run on one `NVIDIA RTX PRO 6000 Blackwell Server Edition` with
driver `580.95.05`. The fixed software identity is Python `3.11.15`, uv
`0.11.28`, NumPy `1.26.4`, JAX `0.5.3`, jaxlib `0.5.3`, Flax `0.10.2`,
PyTorch `2.7.1+cu126`, and h5py `3.13.0`. The evidence command sets
`XLA_PYTHON_CLIENT_PREALLOCATE=false`; every other environment variable whose
name begins `XLA_`, `JAX_`, or `TF_XLA_` is unset. Each artifact records the
sorted matching environment mapping, software versions, GPU count/name, and
driver. The two arms must match exactly. A hardware, driver, package, or XLA/
JAX environment change requires v2.

The 27-field typed resolved config and canonical SHA256 are recorded for each
arm. They may differ only in the declared arm/model variant, exact arm freeze
scope, experiment/output locator fields, and checkpoint/evidence paths. The
ordered 800 sample IDs actually consumed by each arm are recorded and must be
identical element-for-element; their SHA256 must also match. Model PRNG,
loader PRNG, batch boundaries, and all common initialization are paired.

Stage 1 skips the action-expert forward path. Every logged flow loss and every
residual RMS/max-absolute diagnostic is exactly zero. Frozen action/flow
parameter fingerprints are unchanged from anchor to candidate and identical
between arms. Given the canonical explicit evaluation noise/time, all four
anchor/candidate per-window pure-flow arrays must be identical. Violation of
any residual, action, or flow invariant is invalid rather than a scientific
failure.

## Evidence And Artifact Lifecycle

The only accepted main schemas are:

- training: `openpi.sif-v1-training-evidence-v1`;
- evaluation: `openpi.sif-v1-evaluation-v1`;
- paired gate: `openpi.sif-v1-stage100-paired-gate-v1`.

Training, evaluation, and gate artifacts live outside the repository under one
implementation-HEAD-specific run directory. Every artifact and its JSON
SHA256 sidecar is opened with exclusive-create semantics; existing output is a
hard stop and no byte is overwritten. Each downstream artifact records and
verifies the SHA256 of every input artifact and input sidecar.

Every sidecar uses schema `openpi.sif-v1-artifact-sha256-v1`, version `1`, and
contains only the artifact basename, algorithm `sha256`, and lowercase
64-hex artifact digest. It is canonical JSON under the same UTF-8/key-sort/no-
whitespace rule. Its own SHA256 is computed externally and bound by downstream
artifacts, so a sidecar never contains its own digest.

Every main artifact binds the 40-hex implementation Git HEAD, protocol parent,
and three post-commit protocol identities supplied externally at execution
time: the protocol commit SHA, the Git blob ID returned by
`git rev-parse <protocol-commit>:protocol/sif_v1_preregistration.md`, and the
working-tree file SHA256. The implementation HEAD must be a descendant of that
protocol commit, and `protocol/sif_v1_preregistration.md` at implementation
HEAD and in the evidence-producing worktree must be byte-identical to the bound
blob and file SHA256. Every artifact also binds producing script path/SHA256,
schema/version, environment/hardware identity, complete resolved config where
applicable, common and specific parameter manifests, canonical data/order/
metainfo/norm identities, and worktree provenance. Training records every raw
step; evaluation records all 512 per-window sufficient statistics and every
one of the 64 ordered batch loss scalars. The paired gate recomputes every
aggregate, delta, bootstrap replicate, interval, and check from those raw
records.

Before any artifact is created, and again before every downstream artifact,
the worktree has exactly one dirty path: `uv.lock`, with SHA256
`4f70e5e921c973ca3160c769fce446ebe9ddd3d5497bc0bcfe7978fa74ac246c`.
No other dirty or untracked path is allowed. The implementation HEAD, script
bytes, audit identities, data identities, arm order, and worktree provenance
must stay constant for the complete paired chain.

## Absolute SIF Gates

Absolute gates retain evaluation-v3 aggregation so their thresholds remain
comparable to the motivating failed run. The seven losses are the simple mean
of 64 ordered batch scalars, and structural loss is recomputed from those means
with weights `5,2,1,1,1,1,1`. Metrics are global micro estimates recomputed
from the 512 per-window sufficient raw totals. These estimands must not be
substituted with the paired task-macro estimands below.

Metric sufficient statistics retain the frozen evaluation-v3 definitions:
box L1 and aligned GIoU use each arm's own window-assignment valid box views;
mask Dice uses only positive valid matched masks; presence F1 thresholds
derived presence at `0.5` and globally aggregates `TP/FP/FN`; Top-8 recall
aggregates relevant matched slots; temporal retrieval and chance use both
directions of adjacent frames with that arm's independently frame-matched,
same-window galleries; and ID-switch rate counts same-ID targets independently
matched in both adjacent frames.
SIF retrieval uses only `identity_proj` output, while legacy retrieval uses its
legacy slot embedding. All loss scalars are nonnegative. Every count is
nonnegative and integral, and every physical metric lies in its mathematical
domain; violation is invalid before gates run.

All values and raw sufficient statistics must be finite and valid. The
`sif_v1` Step-100 candidate must pass all 12 checks:

1. structural loss is `<= 8.22`;
2. at least five of seven component losses are strictly below the SIF anchor;
3. every component candidate is `<= 1.10 *` its SIF anchor;
4. mean GIoU is `>= 0`;
5. box L1 is `<= 0.35`;
6. mask Dice is `>= 0.15`;
7. presence F1 is `>= 0.40`;
8. Top-8 relevance recall is `>= 0.75`;
9. temporal retrieval minus temporal-retrieval chance is `>= 0.15`;
10. median unclipped global gradient norm over Steps 81-100 is strictly below
    the median over Steps 1-20;
11. the Step 81-100 unclipped-gradient p95 is `< 50`;
12. ID-switch rate is `<= 0.55`.

Gradient median uses NumPy's ordinary even-sample median. The p95 is
`numpy.quantile(last20, 0.95, method="linear")`. The relative component count
and gradient-median inequalities are strict; the other inclusivity is exactly
as written.

## Paired Estimands And Bootstrap

For paired inference, every task metric is recomputed from that task's raw
window sufficient statistics, and the point estimate is the equal-weight mean
of all 40 task-level `sif_v1 - legacy_v1` differences. The seven paired metrics
are mean GIoU, mask Dice, box L1, presence F1, Top-8 relevance recall,
retrieval margin (`temporal_retrieval - temporal_retrieval_chance`), and
ID-switch rate. Every task must have a positive valid denominator for every
metric; otherwise the chain is invalid. Paired task-macro values are not used
for any of the 12 absolute gates.

For the paired `presence_f1` estimand, `legacy_v1` contributes its existing
objectness F1 and `sif_v1` contributes F1 from field-derived noisy-OR presence.
Both threshold at `0.5` against the same assigned visibility targets and use
the same `TP/FP/FN` aggregation; only the prediction source differs.

Generate exactly 10,000 hierarchical paired replicates with
`numpy.random.Generator(numpy.random.PCG64(42))`. Use one generator, one stream,
replicate order `0..9999`, and no metric-specific random draws. Sort suite,
task, and demo strings by ascending UTF-8 byte sequence; sort windows within a
demo by their ordinal in the frozen 512-window evaluation list. For each
replicate, execute this exact draw order:

1. visit each of the four suites in sorted order;
2. within that suite, sample its observed number of tasks uniformly with
   replacement from its sorted task list;
3. for each sampled task occurrence, treat its sorted observed demos as
   destination slots `d=0..D-1`, with destination quota `n_d` equal to the
   number of frozen evaluation windows originally assigned to that demo; draw
   exactly `D` source-demo indices uniformly with replacement from the same
   sorted demo list;
4. visit destination slots in sorted order; for slot `d`, use its drawn source
   demo and sample exactly the destination quota `n_d` windows uniformly with
   replacement from that source demo's sorted window list;
5. apply the resulting single hierarchical index multiset to both arms and all
   seven metrics, recompute raw-total task metrics, and average the sampled 40
   task occurrences equally.

Suite counts are fixed and tasks are sampled at their observed counts with
replacement. Demo source selection is with replacement, but destination demo
slots and their quotas remain fixed; therefore every sampled task occurrence
retains its original total quota of 12 or 13 windows even when a selected
source demo had a different original quota. Repeated task or source-demo
occurrences receive fresh nested draws. Implement every draw with
`Generator.integers(0, n, size=m, endpoint=False, dtype=numpy.int64)` in the
order above, where `m` is the destination count or quota. The 95% percentile interval is
`numpy.quantile(replicates, [0.025, 0.975], method="linear")`; the reported
point estimate is the original 40-task macro estimate, not the bootstrap mean.

Both co-primary superiority gates must pass, with equality failing:

- mean-GIoU delta CI lower bound `> 0`;
- mask-Dice delta CI lower bound `> 0`.

All five non-inferiority gates must also pass, with equality failing:

- box-L1 delta CI upper bound `< +0.02`;
- presence-F1 delta CI lower bound `> -0.05`;
- Top-8-relevance-recall delta CI lower bound `> -0.05`;
- retrieval-margin delta CI lower bound `> -0.02`;
- ID-switch-rate delta CI upper bound `< +0.05`.

There is no post-hoc metric removal, alternate hierarchy, alternate random
stream, multiplicity reinterpretation, or substitution of global-micro for
task-macro effects.

## Decision And Stop Rules

Before training, numerical parity tests must establish float32 agreement of
the JAX noisy-OR and tight-box operators with the frozen audit definitions,
correct production ignore precedence, exact common-parameter identity, finite
JIT gradients, label-independent forward outputs, and exact zero residual.
Operator parity is checked on the frozen audit fixtures with
`numpy.testing.assert_allclose(rtol=1e-6, atol=1e-6)`; categorical partition
and initialization invariants use exact equality.

An identity, provenance, schema, path-manifest, data-order, artifact-lifecycle,
input-domain, denominator, residual, action, flow, or parity failure produces
`INVALID`. It is not counted as evidence for or against SIF. A non-finite
training/evaluation result or out-of-memory condition reached reproducibly by
the otherwise valid frozen HEAD and command is a scientific `FAIL`; batch size,
precision, operator, or data may not be changed to rescue v1. A valid run that
fails any one of the 12 absolute gates, either co-primary gate, or any of the
five non-inferiority gates is also `FAIL`. No equality at a strict paired
boundary passes. Only the conjunction of every prerequisite and gate is
`PASS`.

`FAIL` or `INVALID` stops SIF v1. It cannot promote a 1,000-step run, Stage 2,
rollout, or superiority claim. If external preemption leaves an attempt without
a complete schema-valid artifact plus sidecar, retain every old byte and write
a separate exclusive-create incomplete marker binding the old path, observed
SHA256, attempt ID, and interruption reason. The exact same HEAD and commands
may then use a new exclusive attempt path, but both arms must restart fresh and
no artifact may be mixed across attempts. No complete artifact is overwritten
or reinterpreted. Any scientific, implementation, data, threshold, schema, or
retry-policy change requires `sif_v2`, a new
preregistration file, and a new commit before new evidence. SIF v1 protocol and
artifact bytes remain immutable and may not be amended, relabeled, or given a
post-hoc interpretation.
