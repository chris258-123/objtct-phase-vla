# TORFA Literature Survey

Retrieval date: 2026-07-19. Bibliographic metadata below was checked against
the linked arXiv HTML pages or GitHub API responses. The notes separate source
claims from design implications; no benchmark number is copied into the
experiment record without a matched protocol.

| Source | Verified record | Direct implication for TORFA |
| --- | --- | --- |
| SlotVLA | [arXiv:2511.06754](https://arxiv.org/abs/2511.06754) | Object-centric slots, relation decoding, and temporal instance tracking motivate a compact structured visual interface. |
| Slot Attention | [arXiv:2006.15055](https://arxiv.org/abs/2006.15055) | Competitive attention over learned queries supplies the object-slot extraction primitive. |
| Perceiver IO | [arXiv:2107.14795](https://arxiv.org/abs/2107.14795) | Fixed learned queries can map variable dense inputs to a fixed structured output. |
| OpenPI | [GitHub](https://github.com/Physical-Intelligence/openpi) | The native JAX/NNX pi0.5 flow-matching path is the compatibility boundary; TORFA must preserve it. |
| ControlVLA | [GitHub](https://github.com/ControlVLA/ControlVLA) | A verified open-source VLA reference for control-conditioned representation design; details require paper-specific comparison. |

## Open search terms

The labels "Slot Contrast", "OCR policy generalization", "STORM", and
"Object-Centric World Model" are ambiguous across several papers/projects. They
are tracked in `unresolved_queries.md` rather than assigned unverified titles.
