# SlotVLA

Retrieval date: 2026-07-19. All paper-specific claims below were checked
against the complete v3 paper rather than its abstract.

## Primary sources

- Paper v3: https://arxiv.org/abs/2511.06754v3
- Project page: https://slot-vla.github.io
- LIBERO+ release: https://huggingface.co/libero-plus
- Available reimplementation: https://github.com/slot-vla/slot-vla
  (its own README labels it an unofficial reimplementation)

## Verified source facts

### Two-stage training

1. Stage 1 trains the Task-Aware Object-Centric Encoder. Per-frame Hungarian
   matching aligns predicted slots to annotated objects using box costs. The
   supervised objective combines DETR-style box loss, matched/unmatched
   objectness BCE, pixel-mask BCE, temporal contrastive tracking, and a
   class-weighted task-relevance BCE for the Top-k slot filter.
2. Stage 2 freezes every Stage-1 parameter, introduces the Relation-Centric
   Encoder, and jointly fine-tunes it with the LoRA action decoder. The action
   objective is cross-entropy over discretized action tokens. Object-level
   annotations supervise Stage 1; the paper does not describe passing them
   into the Stage-2 inference path.

This is not the same optimization problem as TORFA: the paper uses an
OpenVLA-style autoregressive action-token decoder, whereas TORFA retains
pi0.5's continuous flow-matching action objective.

### Paper-reported LIBERO+ statistics

LIBERO+ extends four standard LIBERO suites with RGB-D observations, masks,
boxes, persistent instance IDs, and task-relevant object labels. Table I of the
paper reports:

| Subset | Tasks | Layouts | Objects | Task-relevant objects | Frames | Boxes | Task-relevant boxes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L-Object | 10 | 1 | 12 | 2-3 | 72,063 | 570,328 | 285,912 |
| L-Goal | 10 | 1 | 7 | 2-3 | 54,779 | 374,692 | 130,814 |
| L-Spatial | 10 | 10 | 11 | 3-4 | 47,253 | 510,985 | 221,468 |
| L-Long | 10 | 9 | 29 | 3-4 | 84,896 | 487,333 | 257,105 |
| Total | 40 | - | - | - | 258,991 | 1,943,338 | 895,299 |

The paper also states that redundant no-op actions are removed. Its table does
not report demonstration counts. The local protocol's 1,683 source demos and
its frozen train/validation/evaluation split are a separate materialization
fact and must not be presented as a paper-reported statistic.

### Evaluation and reported limits

- The paper uses 16 initial slots for L-Goal and 24 for the other suites, then
  retains four task-relevant object slots. Training uses batch size 64 on three
  A100 GPUs for 50,000 iterations; evaluation uses 20 rollouts per task.
- The paper explicitly reports that its full object-relation model performs
  well on L-Goal and L-Object but reaches 0.60 on L-Spatial and 0.31 on L-Long,
  below OpenVLA's 0.56 on L-Long. Four retained slots cannot cover scenes with
  as many as 29 objects.
- Its stated limitations are full box/mask supervision, limited relation-slot
  capacity in complex scenes, and relations learned only implicitly through
  cross-attention rather than explicit typed relational grounding.

The SlotVLA rollout numbers are not a baseline for the frozen TORFA protocol:
the backbone, action representation, optimizer, split, rollout count, random
seeds, and pairing/statistical tests differ.

## TORFA hypotheses, not established facts

- Carrying more perception slots than action slots may address SlotVLA's
  coverage failure without forcing every visible object into the action
  bottleneck. This remains falsifiable through Top-k recall and L-Long rollout
  failures.
- Explicit directed object relations may improve grounding over SlotVLA's
  implicit relation queries. A matched ablation is required; the original
  paper does not establish this for pi0.5.
- The paper's two-stage separation supports first learning structure and then
  action coupling, but it does not validate TORFA's exact loss weights,
  temporal matching rule, or flow-residual interface.
