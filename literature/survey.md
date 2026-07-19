# TORFA Literature Survey

Retrieval date: 2026-07-19. Bibliographic metadata and method claims were
checked against the linked paper or author repository. Source claims are not
entered into the TORFA result record unless reproduced under the frozen
protocol.

## SIF foundation boundary

SIF addition retrieval date: 2026-07-20.

The Structured Instance Field (SIF) proposal combines five functions in one
17-way categorical field: background/object mask probabilities, object
presence, a differentiable tight box, field-weighted object pooling, and the
spatial support used by a causal identity descriptor. The bounded primary-source
search below establishes adjacent components, but found no exact verified prior
in its fixed corpus that derives all five functions from one explicit
background-plus-object categorical field. This is a bounded-search statement,
not a universal priority claim. The source-by-source comparison and limitations
are in [sif_foundations.md](sif_foundations.md). A 2026-07-20 Phase-2 refresh
covering eight newer object-centric, temporal, and relational VLA records is in
[sif_refresh_2026-07-20.md](sif_refresh_2026-07-20.md).

## Verified source map

| Source | Primary record | Main relation to TORFA | Why its number is not directly comparable |
| --- | --- | --- | --- |
| SlotVLA | [arXiv:2511.06754v3](https://arxiv.org/abs/2511.06754v3) | Supervised task-aware object slots, temporal IDs, implicit relation queries, two-stage training | OpenVLA action tokens, paper-specific LIBERO+ setup, 20 rollouts/task, no matched pi0.5 control |
| Unofficial SlotVLA implementation | [`slot-vla/slot-vla@ebd8565`](https://github.com/slot-vla/slot-vla/tree/ebd856567d04426ac35d6c511ff12e494394a773) | Code evidence for an independent box MLP, binary mask decoder, and binary mask BCE | The repository labels itself unofficial and does not define SIF's single categorical field |
| Slot Attention | [arXiv:2006.15055](https://arxiv.org/abs/2006.15055) | Competitive attention over learned queries supplies the object-slot primitive | Perception method, not a robot-policy benchmark |
| SAVi | [arXiv:2111.12594](https://arxiv.org/abs/2111.12594) | Conditional initialization and recurrent slot propagation support object-centric video | Query/slot propagation is not SIF's field-derived, past-only identity descriptor |
| DETR | [arXiv:2005.12872](https://arxiv.org/abs/2005.12872) | Fixed-cardinality set prediction and bipartite matching | Separate class/box outputs do not make one field determine mask, presence, box, pool, and identity |
| Mask2Former | [arXiv:2112.01527](https://arxiv.org/abs/2112.01527) | Per-query mask prediction and masked attention unify segmentation tasks | Independent query masks are not one background-plus-object categorical partition with all SIF-derived operators |
| TrackFormer | [arXiv:2101.02702](https://arxiv.org/abs/2101.02702) | Track queries carry object hypotheses through time | Identity is propagated by queries rather than restricted to the same categorical field |
| MOTR | [arXiv:2105.03247](https://arxiv.org/abs/2105.03247) | End-to-end tracking with track queries and temporal query interaction | It does not specify SIF's field-to-box/pool/identity coupling |
| QDTrack | [arXiv:2006.06664](https://arxiv.org/abs/2006.06664) | Quasi-dense similarity learning supplies association embeddings | Association embeddings are not constrained to use only SIF field mass, boxes, and causal deltas |
| Perceiver IO | [arXiv:2107.14795](https://arxiv.org/abs/2107.14795) | Fixed learned queries map variable dense inputs to fixed structured outputs | General architecture paper, not LIBERO |
| pi0.5 | [arXiv:2504.16054](https://arxiv.org/abs/2504.16054) | Target VLA family and open-world generalization setting | Policy baseline, not evidence that SIF improves manipulation |
| OpenPI | [GitHub](https://github.com/Physical-Intelligence/openpi) | Native JAX/NNX pi0.5 flow path is TORFA's compatibility boundary | Repository, not a matched TORFA result |
| LIBERO | [arXiv:2306.03310](https://arxiv.org/abs/2306.03310) | Lifelong robot-learning benchmark and task suites | Benchmark design does not establish the representation or its effect |
| ControlVLA | [GitHub](https://github.com/ControlVLA/ControlVLA) | Control-conditioned representation reference | Different model and protocol |
| TriRelVLA | [arXiv:2605.05714v1](https://arxiv.org/abs/2605.05714v1) | Explicit object-hand-task nodes and a typed relational graph | Qwen3-4B, OXE/DROID/CSOT three-stage training, not pi0.5 |
| Oat-VLA | [arXiv:2509.23655v1](https://arxiv.org/abs/2509.23655v1) | Seven object tokens plus nine high-resolution gripper tokens | Autoregressive OpenVLA, standard LIBERO, selected checkpoints |
| TFP | [arXiv:2607.08283v2](https://arxiv.org/abs/2607.08283v2) | Episode-level LTC belief directly modulates the pi0.5 flow decoder | Different training/rollout statistics; its LIBERO-plus is a perturbation benchmark, not SlotVLA LIBERO+ |
| HAMLET | [arXiv:2510.00695v3](https://arxiv.org/abs/2510.00695v3) | Time-contrastive moment tokens and block-causal memory | GR00T/CogACT/OpenVLA-family evaluations, not native pi0.5 |
| muVLA | [arXiv:2606.12497v1](https://arxiv.org/abs/2606.12497v1) | Controlled TBPTT recurrence inside OpenVLA-OFT | Different backbone/action head and MIKASA mixture |
| MemoryVLA | [arXiv:2508.19236v2](https://arxiv.org/abs/2508.19236v2) | Long-term perceptual-cognitive retrieval, fusion, and consolidation | 7B Prismatic plus diffusion expert; best validation checkpoints |
| Present but Not Remembered | [arXiv:2607.03372v1](https://arxiv.org/abs/2607.03372v1) | Residualized probes and causal interventions test whether history is unique and deployed | Frozen Octo/Cronus, open-loop BridgeData pairs, no training or rollout claim |
| Sparse2Act | [arXiv:2606.12759v1](https://arxiv.org/abs/2606.12759v1) | Task-space actions supervise transferable sparse 3D encoders | DP3-style point-cloud policy, LIBERO-10 only, one training seed |

Detailed verified facts, open-source status, limits, and explicitly separated
TORFA hypotheses are in `slotvla.md` and `related_methods.md`. The bounded SIF
comparison is in `sif_foundations.md`.

## Hypothesis boundary

The literature motivates four possible follow-up variables: typed hand/task
relations, event-sensitive episode memory, causal unique-history diagnostics,
and action-aligned 3D. It does not establish that any of them improves the
current TORFA implementation. They remain outside the frozen experiment until
the current gates identify a corresponding failure mode.

SIF is likewise an experiment hypothesis rather than a literature result.
SlotVLA's rollout numbers cannot serve as the pi0.5 baseline because the
backbone, action representation, training path, split, and evaluation protocol
differ. Only a matched preregistered `legacy_v1` versus `sif_v1` comparison can
support a repository-local effect claim.

## Open search terms

The labels "Slot Contrast", "OCR policy generalization", "STORM", and
"Object-Centric World Model" remain ambiguous across several papers/projects.
They stay in `unresolved_queries.md` rather than being assigned unverified
citations.
