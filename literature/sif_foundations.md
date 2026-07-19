# SIF Foundations and Novelty Boundary

Retrieval date: 2026-07-20. Search scope: the twelve primary records in
[survey.md](survey.md), including the fixed unofficial SlotVLA implementation
at commit `ebd856567d04426ac35d6c511ff12e494394a773`. The search is bounded and
does not support universal priority claims.

## Target representation

For one view and frame, SIF is a categorical distribution over background and
`K=16` object channels at every field location. The protocol derives from the
same field:

1. each object's spatial mask probability;
2. presence through a stable noisy-OR over that channel;
3. a differentiable tight box through conditional expected first/last occupied
   boundaries;
4. a mass-normalized object feature pool; and
5. the spatial support used by a causal temporal identity descriptor.

The claim under examination is this shared-source constraint. It is not a
priority claim about slots, masks, boxes, pooling, or tracking individually.

## SlotVLA transfer boundary

[SlotVLA v3](https://arxiv.org/abs/2511.06754v3) supplies the closest task-level
motivation: task-aware object slots, per-frame Hungarian matching, temporal
identity learning, task relevance, and relation-centric processing for robot
manipulation. It also uses an OpenVLA-style autoregressive action path rather
than the native pi0.5 flow path, so its reported policy results are not a
matched baseline for this project.

The fixed
[`slot-vla/slot-vla@ebd8565`](https://github.com/slot-vla/slot-vla/tree/ebd856567d04426ac35d6c511ff12e494394a773)
repository is explicitly unofficial, but it makes the output factorization
auditable. Its model defines an independent box MLP and an independent binary
mask decoder; its segmentation criterion is binary cross-entropy with logits.
The relevant definitions are in
[`modeling_prismatic.py`](https://github.com/slot-vla/slot-vla/blob/ebd856567d04426ac35d6c511ff12e494394a773/prismatic/extern/hf/modeling_prismatic.py)
and
[`training_losses.py`](https://github.com/slot-vla/slot-vla/blob/ebd856567d04426ac35d6c511ff12e494394a773/prismatic/losses/training_losses.py).
Consequently, SlotVLA does not document the exact SIF constraint in which one
categorical field simultaneously determines all five derived quantities.

## Component lineage

| Lineage | Primary evidence | What is adopted | What remains different |
| --- | --- | --- | --- |
| Object factorization | [Slot Attention](https://arxiv.org/abs/2006.15055) | Competitive iterative assignment into a fixed slot set | No categorical field-to-box/identity contract |
| Object-centric video | [SAVi](https://arxiv.org/abs/2111.12594) | Conditional initialization and temporal propagation motivate persistent object state | SIF identity is explicitly past-only and field-derived rather than query carry alone |
| Set prediction | [DETR](https://arxiv.org/abs/2005.12872) | Fixed-cardinality predictions and Hungarian assignment | DETR keeps class/box outputs separate and does not use one field for all five functions |
| Segmentation | [Mask2Former](https://arxiv.org/abs/2112.01527) | Per-query mask prediction and masked attention establish field-like spatial support | Independent query masks are not one background-plus-object categorical partition with derived presence, box, pool, and identity |
| Query tracking | [TrackFormer](https://arxiv.org/abs/2101.02702) | Track queries motivate temporal object continuity | Identity is carried by queries, not restricted to a field-derived descriptor |
| End-to-end tracking | [MOTR](https://arxiv.org/abs/2105.03247) | Track-query interaction motivates joint temporal assignment | It does not specify SIF's shared categorical source constraint |
| Embedding association | [QDTrack](https://arxiv.org/abs/2006.06664) | Quasi-dense similarity learning motivates discriminative identity embeddings | Its association embedding is not derived only from SIF mask mass, boxes, and past deltas |
| Robot-policy substrate | [pi0.5](https://arxiv.org/abs/2504.16054), [official OpenPI](https://github.com/Physical-Intelligence/openpi) | The matched policy family and implementation boundary | Neither source reports the proposed SIF branch or an SIF-vs-legacy result |
| Benchmark substrate | [LIBERO](https://arxiv.org/abs/2306.03310) | Task suites and lifelong-transfer evaluation context | A benchmark does not establish representation novelty or efficacy |

## Exact comparison surface

| Quantity | Adjacent mechanisms in the bounded corpus | SIF preregistration constraint |
| --- | --- | --- |
| Mask | SlotVLA binary per-slot head; Mask2Former per-query masks | One object channel of a 17-way categorical field |
| Presence | SlotVLA objectness/task-aware supervision; DETR set classification | Stable noisy-OR of the same object channel |
| Tight box | SlotVLA/DETR independent box MLP outputs | Conditional expected first/last boundary of the same field |
| Object pool | Slot-based/query features in object-centric models | Feature average normalized by the same field mass |
| Identity | SAVi propagation, TrackFormer/MOTR queries, QDTrack embeddings | Shared MLP fed only by the field-derived pool, two-view boxes, and causal past-only box deltas |

This table defines a falsifiable architectural boundary. It does not imply that
the SIF coupling is better than independent heads; that is reserved for the
paired preregistered experiment.

## Bounded novelty statement

Within the fixed sources above, no exact verified prior was found that uses one
explicit background-plus-object categorical field to determine mask, presence,
tight box, mass-normalized object pool, and temporal identity. This statement
is limited by the source set, versions, and retrieval date. It must not be
rewritten as a universal priority claim, and it must be revised if a later
verified source supplies an exact match.
