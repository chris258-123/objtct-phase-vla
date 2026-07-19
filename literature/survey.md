# TORFA Literature Survey

Retrieval date: 2026-07-19. Bibliographic metadata and method claims were
checked against the linked paper or author repository. Source claims are not
entered into the TORFA result record unless reproduced under the frozen
protocol.

## Verified source map

| Source | Primary record | Main relation to TORFA | Why its number is not directly comparable |
| --- | --- | --- | --- |
| SlotVLA | [arXiv:2511.06754v3](https://arxiv.org/abs/2511.06754v3) | Supervised task-aware object slots, temporal IDs, implicit relation queries, two-stage training | OpenVLA action tokens, paper-specific LIBERO+ setup, 20 rollouts/task, no matched pi0.5 control |
| Slot Attention | [arXiv:2006.15055](https://arxiv.org/abs/2006.15055) | Competitive attention over learned queries supplies the object-slot primitive | Perception method, not a robot-policy benchmark |
| Perceiver IO | [arXiv:2107.14795](https://arxiv.org/abs/2107.14795) | Fixed learned queries map variable dense inputs to fixed structured outputs | General architecture paper, not LIBERO |
| OpenPI | [GitHub](https://github.com/Physical-Intelligence/openpi) | Native JAX/NNX pi0.5 flow path is TORFA's compatibility boundary | Repository, not a matched TORFA result |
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
TORFA hypotheses are in `slotvla.md` and `related_methods.md`.

## Hypothesis boundary

The literature motivates four possible follow-up variables: typed hand/task
relations, event-sensitive episode memory, causal unique-history diagnostics,
and action-aligned 3D. It does not establish that any of them improves the
current TORFA implementation. They remain outside the frozen experiment until
the current gates identify a corresponding failure mode.

## Open search terms

The labels "Slot Contrast", "OCR policy generalization", "STORM", and
"Object-Centric World Model" remain ambiguous across several papers/projects.
They stay in `unresolved_queries.md` rather than being assigned unverified
citations.
