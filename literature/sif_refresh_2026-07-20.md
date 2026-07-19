# SIF Phase-2 Literature Refresh

Retrieval date: 2026-07-20. This is a bounded refresh of the fixed corpus in
[`sif_foundations.md`](sif_foundations.md), not a systematic-review or universal
priority claim. The search focused on 2024-2026 object-centric, slot-based, and
scene-state VLA methods; pi0/pi0.5-style adaptation; and LIBERO work on object
relations, temporal correspondence, and identity.

## Search record

Primary sources were the arXiv API and paper HTML/PDF, OpenReview public notes,
author project pages, and GitHub repositories. Exact-title and arXiv-ID batch
queries to Semantic Scholar were used for existence and metadata
deduplication. All eight records below matched their title and year exactly.

The reproducible query families were:

- arXiv: `all:"object-centric" AND all:"vision-language-action"`
- arXiv: `all:slot AND (all:"vision-language-action" OR all:VLA) AND all:robot`
- arXiv: `all:"scene graph" AND (all:"vision-language-action" OR all:VLA)`
- arXiv: `all:tracking AND all:"vision-language-action" AND all:object`
- arXiv: `all:relation AND all:"vision-language-action" AND all:manipulation`
- arXiv: `all:LIBERO AND (all:"object-centric" OR all:relation OR all:tracking)`
- arXiv: `all:"flow matching" AND all:"object-centric" AND all:robot`
- arXiv: `all:"object identity" AND all:robot AND all:temporal`
- arXiv: `all:"pi0.5" OR all:"pi 0.5"`
- OpenReview terms: `object-centric vision-language-action`,
  `slot robot manipulation`, `LIBERO object relation`,
  `LIBERO temporal memory`, and `pi0.5 adaptation`
- GitHub: exact paper title and method-name searches, followed by README and
  repository-tree inspection; third-party repositories were not treated as
  author code.

Records were included only when a canonical paper or public OpenReview record
was available and the method directly addressed at least one search dimension.
Navigation, autonomous-driving, generic VLM spatial reasoning, and records
already present in `survey.md` were excluded.

## Newly verified sources

### OA-WAM

- Title: *OA-WAM: Object-Addressable World Action Model for Robust Robot
  Manipulation*
- Authors: Yushan Liu, Peibo Sun, Shoujie Li, Yifan Xie, Lingfeng Zhang,
  Xintao Chao, Shiyuan Dong, Fang Chen, Xiao-Ping Zhang, and Wenbo Ding
- Year/status: 2026 arXiv preprint
- Paper: https://arxiv.org/abs/2605.06481
- Code: no author repository was found; an unverified third-party
  reproduction was excluded.
- Difference from SIF-TORFA: this is the closest new neighbor, but its factors
  are explicitly separate. Slot content is refreshed from SAM 3 masks and
  DINOv3 features, an identity address is computed at the first frame and then
  frozen, and a world head regresses later slot content and pose. It does not
  derive mask, presence, tight box, visual pool, and identity from one
  categorical field.

### Embodied-SlotSSM and LIBERO-Mem

- Title: *Rethinking Progression of Memory State in Robotic Manipulation: An
  Object-Centric Perspective*
- Authors: Nhat Chung, Taisei Hanyu, Toan Nguyen, Huy Le, Frederick Bumgarner,
  Duy Minh Ho Nguyen, Khoa Vo, Kashu Yamazaki, Chase Rainwater, Tung Kieu,
  Anh Nguyen, and Ngan Le
- Year/status: 2025 preprint; paper states acceptance at AAAI 2026
- Paper: https://arxiv.org/abs/2511.11478
- Benchmark/data: https://github.com/libero-mem/libero-mem
- Model code: https://github.com/libero-mem/naive-e-slotssm; that repository
  explicitly labels itself an unofficial reimplementation.
- Difference from SIF-TORFA: identity is maintained by initializing each
  frame's Slot Attention state from the previous frame, temporal contrastive
  training, and SlotSSM progression. LIBERO-Mem tests object motion, sequence,
  relational history, and occlusion. Neither the paper nor the released model
  path specifies SIF's five-way shared categorical source.

### ConsisVLA-4D

- Title: *ConsisVLA-4D: Advancing Spatiotemporal Consistency in Efficient
  3D-Perception and 4D-Reasoning for Robotic Manipulation*
- Authors: Wei Li, Jizhihui Liu, Li Yixing, Junwen Tong, Rui Shao, and
  Liqiang Nie
- Year/status: CVPR 2026
- Paper: https://arxiv.org/abs/2605.05126
- Code: https://github.com/iLearn-Lab/CVPR26-ConsisVLA-4D
- Difference from SIF-TORFA: CV-Aligner filters instruction-relevant tokens and
  aligns objects across views, CO-Fuser aggregates cross-object geometry, and
  CS-Thinker reasons over subsequent scene dynamics. This is an OpenVLA-style
  token pipeline, not a native pi0.5 field whose probabilities uniquely
  determine SIF's masks, presence, boxes, pooling, and causal identity.

### EvoScene-VLA

- Title: *EvoScene-VLA: Evolving Scene Beliefs Inside the Action Decoder for
  Chunked Robot Control*
- Authors: Chushan Zhang, Ruihan Lu, Jinguang Tong, Xuesong Li, Yikai Wang,
  and Hongdong Li
- Year/status: 2026 arXiv preprint
- Paper: https://arxiv.org/abs/2605.21862
- Code: no author repository was found.
- Difference from SIF-TORFA: per-view observation slots and recurrent prior
  slots are updated by action-scene co-denoising. The action term uses the
  standard pi0.5 flow-matching loss, but the evaluated policy is initialized
  from LingBot-VLA and its scene slots are trained with separate depth and 3D
  teacher targets. They are not instance categorical fields and do not define
  SIF's field-derived identity contract.

### MaskWAM

- Title: *MaskWAM: Unifying Mask Prompting and Prediction for World-Action
  Models*
- Authors: Hanyang Yu, Haitao Lin, Jingbo Zhang, Wenyao Zhang, Chenghao Gu,
  Heng Li, and Ping Tan
- Year/status: 2026 arXiv preprint
- Paper: https://arxiv.org/abs/2606.13515
- Code: https://github.com/hanyangyu1021/maskwam
- Difference from SIF-TORFA: a first-frame binary target mask is an optional
  prompt and future binary masks are predicted alongside RGB and actions. Even
  though these streams share a world-action transformer, there is no
  background-plus-object categorical competition and no derivation of
  presence, tight box, mass-normalized pool, or temporal identity from the
  mask stream.

### JOPAT

- Title: *Point Tracking Improves World Action Models*
- Authors: Jiarui Guan, Wenshuai Zhao, Yue Pei, Ziliang Chen, Arno Solin, and
  Juho Kannala
- Year/status: 2026 arXiv preprint
- Paper: https://arxiv.org/abs/2605.23856
- Code: no author repository was found.
- Difference from SIF-TORFA: JOPAT jointly denoises visual latents, dense 2D
  point tracks, visibility, and actions. Tracks provide correspondence through
  occlusion, but query points are not semantic object channels; visibility is
  a separate BCE-supervised head, and there is no shared instance field or
  field-derived object identity.

### EmbodimentSemantic

- Title: *EmbodimentSemantic: A Spatial Scene-Graph Dataset and Benchmark for
  Vision-Language Models on Embodied Manipulation Trajectories*
- Authors: Hassan Jaber, Refinath S N, Luca Cagliero, Christopher E. Mower,
  and Haitham Bou-Ammar
- Year/status: 2026 arXiv preprint and public benchmark
- Paper: https://arxiv.org/abs/2607.00020
- Code/data: https://github.com/SemanticVLA/EmbodimentSemantic
- Difference from SIF-TORFA: the contribution is directed
  object-relation-object ground truth and evaluation, including a LIBERO
  subset. Its pi0/pi0.5 study injects simulator-derived scene-graph text into
  the prompt without retraining. This is neither a learned native field nor an
  architectural prior, and the reported task effects include both gains and
  regressions.

### HiMem-WAM

- Title: *HiMem-WAM: Hierarchical Memory-Gated World Action Models for Robotic
  Manipulation*
- Authors: Xiaoquan Sun, Ruijian Zhang, Chen Cao, Yihan Sun, Jiahui Chen,
  Zetian Xu, Bo Chen, Haijier Chen, Zhen Yang, Jiarun Zhu, Yijun Hong,
  JingZhe Xu, Jingrui Pang, Mingqi Yuan, and Jiayu Chen
- Year/status: 2026 arXiv preprint and OpenReview public article
- OpenReview: https://openreview.net/forum?id=Xb7nnCmUMk
- Paper: https://arxiv.org/abs/2606.10363
- Code: https://github.com/Agentic-Intelligence-Lab/HiMem-WAM
- Difference from SIF-TORFA: motion and skill latents drive a
  boundary-triggered memory gate that writes compact task states. This is
  event-level episode memory rather than object-instance identity, and it does
  not define any categorical spatial field or the five shared SIF operators.

## Bounded novelty conclusion

No novelty-changing source was found. OA-WAM is the strongest adjacent result
because it combines object slots, explicit identity addressing, a world head,
and continuous flow-matching actions. Its paper nevertheless makes the
opposite factorization explicit: upstream masks and appearance produce mutable
content, a separate frozen address supplies identity, and another head predicts
pose. The other records cover recurrent slots, cross-view object alignment,
scene belief, binary mask prediction, point correspondence, scene graphs, or
event memory, but none specifies one explicit background-plus-object
categorical field as the sole source of mask, presence, tight box,
mass-normalized visual pool, and causal temporal identity.

The bounded novelty statement in `sif_foundations.md` therefore remains valid
for the expanded corpus. This does not establish universal priority and must be
revisited if a later primary source documents the exact shared-source
constraint.

## Verification limits

- Semantic Scholar exact matches verify that the records exist and that basic
  metadata agree; they do not validate method claims or reported performance.
- Only Embodied-SlotSSM and ConsisVLA-4D state peer-reviewed acceptances in the
  checked primary records. The other papers remain preprints or public
  benchmark/project records at retrieval time.
- No training result, checkpoint, or rollout claim from these sources was
  reproduced. Their numbers are not controls for the preregistered paired
  `legacy_v1` versus `sif_v1` experiment.
- GitHub state is mutable. MaskWAM's README still says code is forthcoming
  while model and training files are present; Embodied-SlotSSM's available
  model repository calls itself unofficial; OA-WAM, EvoScene-VLA, and JOPAT
  had no verified author code link at retrieval time.
- Search coverage is English-language and bounded to the listed databases,
  queries, date range, and retrieval date. It cannot support a universal
  absence claim.
