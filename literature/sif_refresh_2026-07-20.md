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
deduplication for the original eight records; all eight matched their title and
year exactly. A first follow-up pass added nine records verified against arXiv
metadata and HTML, author project pages, and official GitHub metadata and
README files. A second investigator pass added nine more records using the same
primary-source standard. Neither follow-up assigned an unchecked Semantic
Scholar or OpenReview verification status.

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

## SlotVLA follow-up check

An exact SlotVLA follow-up search found no new paper record: the arXiv exact
query still returned only `2511.06754`, and the OpenAlex
[work record](https://openalex.org/W4416158343) returned `cited_by_count=0` in
this [bounded API query](https://api.openalex.org/works/W4416158343?select=id,display_name,cited_by_count,ids,publication_year)
at retrieval time. The SlotVLA project page still linked
https://github.com/slot-vla/slot-vla; that repository continued to describe
itself as an unofficial reimplementation, and its checked HEAD remained
`ebd8565`. These bounded observations do not establish absence outside the
queried sources.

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
- Difference from SIF-TORFA: this newly retrieved method overlaps directly with
  the object-slot and identity dimensions, but its factors are explicitly
  separate. Slot content is refreshed from SAM 3 masks and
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

## Follow-up verified sources

The following nine records were added by the follow-up pass on 2026-07-20.
Any performance claim in these papers remains source-reported and
unreproduced; no performance number from them is used as evidence or copied
into this record.

### OFlow

- Title: *OFlow: Injecting Object-Aware Temporal Flow Matching for Robust
  Robotic Manipulation*
- Authors: Kuanning Wang, Ke Fan, Chenhao Qiu, Zeyu Shangguan, Yuqian Fu,
  Yanwei Fu, Daniel Seita, and Xiangyang Xue
- Year/status: 2026 arXiv preprint
- Paper: https://arxiv.org/abs/2604.17876
- Code: no author project or repository link was present in the checked paper,
  and no official repository was verified by exact-title GitHub search.
- Method: temporal flow matching predicts future DINOv2 semantic latents,
  hierarchical object-aware factorization forms object prototypes, and a
  ControlNet-style path conditions a continuous flow-matching action policy.
- Difference from native pi0.5 SIF: OFlow's policy is its own action-flow
  pipeline; pi0 and pi0-FAST are comparison rows, not the implementation
  substrate. Its future prototypes are not a background-plus-object
  categorical field and do not jointly derive SIF presence, tight box,
  mass-normalized pool, and causal identity.
- Frozen-v1 decision: future semantic prediction is a new experimental
  variable and the method has no verified author code. It cannot alter the
  preregistered SIF v1 schema, losses, or gates; a future-latent comparison
  would require a later separately preregistered method version.

### ControlVLA

- Title: *ControlVLA: Few-shot Object-centric Adaptation for Pre-trained
  Vision-Language-Action Models*
- Authors: Puhao Li, Yingying Wu, Ziheng Xi, Wanlin Li, Yuzhe Huang,
  Zhiyuan Zhang, Yinghan Chen, Jianan Wang, Song-Chun Zhu, Tengyu Liu, and
  Siyuan Huang
- Year/status: 2025; the official repository identifies the work as CoRL 2025
- Paper: https://arxiv.org/abs/2506.16211
- Project: https://controlvla.github.io
- Code: https://github.com/ControlVLA/ControlVLA
- Retrieval-time repository commit:
  https://github.com/ControlVLA/ControlVLA/commit/0355e7614530c5e4e582c5465d609d677be7b1a8
- Method: a ControlNet-style architecture uses zero-initialized projection
  layers to add object-centric conditions while adapting a pretrained VLA from
  few demonstrations.
- Difference from native pi0.5 SIF: the released implementation uses an
  object-centric annotation pipeline around a pretrained policy rather than a
  native OpenPI/pi0.5 field. Its condition branch does not make one
  categorical source determine all five SIF quantities.
- Frozen-v1 decision: its backbone, data regime, and real-robot few-shot target
  differ from the matched LIBERO experiment, so it is not a v1 control and
  does not change the frozen protocol.

### OBEYED-VLA

- Title: *Clutter-Robust Vision-Language-Action Models through Object-Centric
  and Geometry Grounding*
- Authors: Khoa Vo, Taisei Hanyu, Yuki Ikebe, Trong Thang Pham, Nhat Chung,
  Minh Nhat Vu, Duy Nguyen Ho Minh, Anh Nguyen, Anthony Gunderman,
  Chase Rainwater, and Ngan Le
- Year/status: 2025 arXiv preprint; v2 updated in 2026 and marked under review
- Paper: https://arxiv.org/abs/2512.22519
- Project: https://uark-aicv.github.io/OBEYED_VLA
- Code: https://github.com/UARK-AICV/OBEYED_VLA
- Retrieval-time repository commit:
  https://github.com/UARK-AICV/OBEYED_VLA/commit/edca92d32c9aec020889c31bdb86c6f3d0dd0c67
- Method: a VLM selects task-relevant object regions across views, a geometric
  stage emphasizes their 3D structure, and the resulting grounded views are
  passed to a pretrained VLA.
- Difference from native pi0.5 SIF: the official README says action reasoning
  uses OpenPI, but the release contains only the perception-grounding module,
  not the action policy or robot interface. It produces external grounded
  views instead of an internal shared categorical field.
- Frozen-v1 decision: adding this perception pipeline would change both inputs
  and attribution, and the public release cannot reproduce the complete
  policy. It therefore requires a new protocol rather than a v1 change.

### LiLo-VLA

- Title: *LiLo-VLA: Compositional Long-Horizon Manipulation via Linked
  Object-Centric Policies*
- Authors: Yue Yang, Shuo Cheng, Yu Fang, Homanga Bharadhwaj, Mingyu Ding,
  Gedas Bertasius, and Daniel Szafir
- Year/status: 2026 arXiv preprint
- Paper: https://arxiv.org/abs/2602.21531
- Project: https://yy-gx.github.io/LiLo-VLA/
- Code/benchmark: https://github.com/YY-GX/LiLo-VLA; the checked README states
  that the release contains the benchmark only, not the full policy code.
- Retrieval-time repository commit:
  https://github.com/YY-GX/LiLo-VLA/commit/1bbb6791c86efd8c9195411879f760e0f341369e
- Method: a reaching module handles global transport, an object-centric
  interaction module acts on isolated objects of interest, and dynamic
  replanning links the components for long-horizon tasks.
- Difference from native pi0.5 SIF: this is a modular policy and planning
  decomposition. pi0.5 is a comparison policy, not the method substrate, and
  no field-derived mask, box, pool, or identity contract is defined.
- Frozen-v1 decision: its LIBERO-Long++ and Ultra-Long suites and system-level
  factors are outside the matched standard-LIBERO protocol. The benchmark can
  inform later evaluation but cannot modify v1.

### PRISM and ReMemBench

- Title: *Scaling Short-Term Memory of Visuomotor Policies for Long-Horizon
  Tasks*
- Authors: Rutav Shah, Rajat Kumar Jenamani, Xiaohan Zhang, Lingfeng Sun,
  Roberto Martin-Martin, Yuke Zhu, Deva Ramanan, and Karl Schmeckpeper
- Year/status: 2026 arXiv preprint
- Paper: https://arxiv.org/abs/2606.16178
- Project: https://shahrutav.github.io/short-term-memory
- Code/benchmark: https://github.com/ShahRutav/ReMemBench
- Retrieval-time repository commit:
  https://github.com/ShahRutav/ReMemBench/commit/f509073b0faced71a2d94f11714548ac507852cc
- Method: PRISM uses gated attention to filter retrieved history and a
  hierarchical architecture to compress local information before integrating
  temporally extended dependencies; ReMemBench targets distinct forms of
  short-term memory in manipulation.
- Difference from native pi0.5 SIF: this is an independent visuomotor memory
  architecture evaluated against pretrained VLA baselines, not a native
  pi0.5 branch. History compression and retrieval do not define an
  object-instance categorical field.
- Frozen-v1 decision: the longer temporal scale and benchmark are new
  variables. They may motivate an equal-capacity memory control only after a
  relevant v1 failure and under a new preregistration.

### OptimusVLA

- Title: *Global Prior Meets Local Consistency: Dual-Memory Augmented
  Vision-Language-Action Model for Efficient Robotic Manipulation*
- Authors: Zaijing Li, Bing Hu, Rui Shao, Gongwei Chen, Dongmei Jiang,
  Pengwei Xie, Jianye Hao, and Liqiang Nie
- Year/status: CVPR 2026
- Paper: https://arxiv.org/abs/2602.20200
- Project: https://cybertronagent.github.io/OptimusVLA.github.io/
- Code: https://github.com/iLearn-Lab/CVPR26-OptimusVLA; the older
  `JiuTian-VL/OptimusVLA` URL redirects to this repository. The release
  provides an inference overlay and memory assets but not the base pi0.5
  checkpoint.
- Retrieval-time repository commit:
  https://github.com/iLearn-Lab/CVPR26-OptimusVLA/commit/6d0c26bdd0efb5921d14844b9024e458a2e00fc7
- Method: Global Prior Memory retrieves task-level action priors to replace
  isotropic-noise initialization, while Local Consistency Memory models
  executed action history to supply progress and consistency constraints.
- Difference from native pi0.5 SIF: the paper initializes from pi0.5 and is a
  newly retrieved source on the target policy substrate, but its memory
  operates on action initialization and history. It does not produce the SIF
  instance field or any of the five field-derived quantities.
- Frozen-v1 decision: adopting it would change the sampling prior, temporal
  constraint, and training recipe simultaneously, destroying SIF-only paired
  attribution. It is an external reference for a separately preregistered
  experiment, not a v1 modification.

### MemoryVLA++

- Title: *MemoryVLA++: Temporal Modeling via Memory and Imagination in
  Vision-Language-Action Models*
- Authors: Hao Shi, Weiye Li, Bin Xie, Yulin Wang, Renping Zhou, Tiancai Wang,
  Xiangyu Zhang, Ping Luo, and Gao Huang
- Year/status: 2026 arXiv preprint
- Paper: https://arxiv.org/abs/2606.09827
- Project: https://shihao1895.github.io/MemoryVLA-PP-Web
- Code: the project page links to the earlier MemoryVLA repository at
  https://github.com/shihao1895/MemoryVLA; no independent MemoryVLA++ training
  implementation was verified.
- Retrieval-time repository commit:
  https://github.com/shihao1895/MemoryVLA/commit/d732ea9072bc063399ccc817aed74ab172eb50be
- Method: working-memory tokens retrieve from a perceptual-cognitive memory
  bank, the bank is consolidated to remove redundancy, and a world model
  imagines future latents that condition a diffusion action expert under
  memory guidance.
- Difference from native pi0.5 SIF: this extends external memory with future
  imagination; pi0 is a comparison or reproduced baseline rather than the
  implementation substrate. It does not impose SIF's single-field contract.
- Frozen-v1 decision: memory, imagination, action expert, checkpoint selection,
  and training protocol are added factors, and independent code was not
  verified. It remains a hypothesis only for a later separately preregistered
  method version.

### LaMem-VLA

- Title: *Dual Latent Memory in Vision-Language-Action Models for Robotic
  Manipulation*
- Authors: Hongyu Qu, Jianzhe Gao, Xiaobin Hu, Shaohuan Yang, Xinlei Yu,
  Rui Yan, Wenguan Wang, Xiangbo Shu, and Shuicheng Yan
- Year/status: 2026 arXiv preprint
- Paper: https://arxiv.org/abs/2607.07608
- Code/project: https://github.com/quhongyu/LaMem-VLA; the author-linked
  repository was a size-one placeholder at retrieval time, not a runnable
  training release.
- Retrieval-time repository commit:
  https://github.com/quhongyu/LaMem-VLA/commit/69c0a4a5ee2e96bbd54109388e8f22b0b2d9923e
- Method: a curator organizes short- and long-term memory vaults, a seeker
  retrieves evidence, a condenser reconstructs compact latent memory tokens,
  and a weaver inserts them into the VLA embedding sequence.
- Difference from native pi0.5 SIF: the paper uses a CogACT-style reasoning and
  diffusion-action path rather than pi0.5. Its tokens represent historical
  evidence, not field-derived object identity.
- Frozen-v1 decision: its backbone and context contract differ, and no runnable
  author implementation was available. It cannot affect the frozen v1 design.

### TempoFit

- Title: *TempoFit: Plug-and-Play Layer-Wise Temporal KV Memory for
  Long-Horizon Vision-Language-Action Manipulation*
- Authors: Jun Sun, Boyu Yang, Jiahao Zhang, Ning Ma, Chencheng Wu,
  Siqing Zhang, Yiou Huang, Qiufeng Wang, Shan Liang, and Yaran Chen
- Year/status: 2026 arXiv preprint
- Paper: https://arxiv.org/abs/2603.07647
- Code/project: https://github.com/LucioSunj/TempoFit; the author-linked
  repository was a size-one placeholder at retrieval time, not a runnable
  release.
- Retrieval-time repository commit:
  https://github.com/LucioSunj/TempoFit/commit/0e6c0154f24c3b941c5ef1dcaf1e5e12393f2f15
- Method: a frozen VLA stores FIFO prefix keys and values at selected layers,
  retrieves them with parameter-free key-to-key matching and a fixed recency
  bias, and injects the result by norm-preserving residual loading.
- Difference from native pi0.5 SIF: this is a training-free runtime KV-memory
  retrofit, not an object-slot or relation representation, and the paper does
  not document a native pi0.5 implementation or SIF's shared-source rule.
- Frozen-v1 decision: it is a separate temporal retrofit and does not meet the
  project's native-method boundary. It can be recorded as a rejected or future
  control but cannot enter v1.

## Second investigator follow-up

The following nine records were verified on 2026-07-20 against arXiv metadata
and HTML plus the listed author project pages and repositories. Every
performance statement below is source-reported and unreproduced.

### PriorVLA

- Title: *PriorVLA: Prior-Preserving Adaptation for Vision-Language-Action
  Models*
- Authors: Xinyu Guo, Bin Xie, Wei Chai, Xianchi Deng, Tiancai Wang,
  Zhengxing Wu, and Xingyu Chen
- Year/status: 2026 arXiv preprint
- Paper: https://arxiv.org/abs/2605.10925
- Project: https://priorvla.github.io/
- Code: https://github.com/xinyuguo1566/PriorVLA; at retrieval time the
  repository contained a README that said code would be released soon, not a
  runnable training implementation.
- Retrieval-time repository commit:
  https://github.com/xinyuguo1566/PriorVLA/commit/2e53b1c88f680186f1fb732a45146519bdc59062
- WHY: ordinary full fine-tuning treats pretraining only as initialization and
  can move broad scene and motor priors toward narrow downstream patterns.
- HOW: a frozen Prior Expert remains a read-only action-prior source, an
  Adaptation Expert learns the target task, and Expert Queries retrieve both
  VLM scene priors and Prior-Expert motor priors for the trainable expert.
- WHAT: the paper reports updating 25% as many parameters as full fine-tuning
  and `99.1%` average success on standard LIBERO using evaluation seed 7,
  50 rollouts per task, and the best checkpoint selected from 20k-30k steps.
  PriorVLA did not
  retrain its pi0.5 comparator. Its `96.9%` is a one-decimal transcription of
  the `96.85%` macro average of the official OpenPI suite rates
  `98.8/98.2/98.0/92.4` for the 30k fine-tuned model, as recorded in the
  [OpenPI LIBERO README](https://github.com/Physical-Intelligence/openpi/blob/main/examples/libero/README.md).
  The PriorVLA settings and both aggregate values are source-reported and
  unreproduced here; the comparison is not a matched retrain under one data,
  seed, checkpoint-selection, or evaluation lifecycle.
- Difference from native pi0.5 SIF: PriorVLA is a newly retrieved native-pi0.5
  adaptation comparator, but it preserves and queries a frozen action expert.
  It has no background-plus-object field and does not derive mask, presence,
  box, visual pool, or temporal identity.
- Reuse/reproduction status: its prior-preservation question is relevant to a
  later matched comparator, but no implementation was available to reuse or
  reproduce in this refresh.

### FoMoVLA

- Title: *FoMoVLA: Bridging Visual Foresight and Motion Guidance for
  Vision-Language-Action Models*
- Authors: Wei Li, Peijin Jia, Yuan Ma, Xuefeng Jiang, Titong Jiang,
  Sheng Sun, Yujian Li, Xin Wen, Han Hong, Zhikang Liu, Bailin Li, and Kun Zhan
- Year/status: 2026 arXiv preprint
- Paper: https://arxiv.org/abs/2607.14739
- Project: https://liauto-research.github.io/FoMoVLA
- Repository: https://github.com/liauto-research/FoMoVLA; the checked tree
  contained the project website and static assets, not model or training code.
- Retrieval-time repository commit:
  https://github.com/liauto-research/FoMoVLA/commit/21def121c89840a2a1e89b3011ca6b5a71e05cb1
- WHY: future-state prediction says where a scene may go but does not specify
  the continuous motion path needed to reach it.
- HOW: compact tokens decode future visual features, a sparse 2D point tracker
  predicts temporal trajectories, and future-conditioned cross-attention
  couples anticipated state with motion guidance. The auxiliary prediction
  heads are used during training rather than policy deployment.
- WHAT: the paper reports `98.8%` on standard LIBERO and `80.5%` on
  LIBERO-Plus. These values are source-reported and unreproduced.
- Difference from native pi0.5 SIF: future features and point tracks are
  complementary but separate signals. Points are not semantic instance
  channels, and neither signal defines SIF's categorical competition,
  presence, tight box, mass-normalized pool, or causal identity.
- Reuse/reproduction status: the project assets document the method, but the
  absence of released training code prevents direct reuse or reproduction.

### AffordanceVLA

- Title: *AffordanceVLA: A Vision-Language-Action Model Empowering Action
  Generation through Affordance-Aware Understanding*
- Authors: Qize Yu, Jiadi You, Yuran Wang, Jiaqi Liang, Bowen Ping, Yang Tian,
  Yue Chen, Minghong Cai, Zeying Gong, Ruihai Wu, Yinchuan Li, Junwei Liang,
  and Yingcong Chen
- Year/status: 2026 arXiv preprint
- Paper: https://arxiv.org/abs/2606.06155
- Project: https://skywalker-yqz.github.io/AffordanceVLA/
- Code: https://github.com/Skywalker-yqz/AffordanceVLA, MIT licensed
- Retrieval-time repository commit:
  https://github.com/Skywalker-yqz/AffordanceVLA/commit/7689e423fc264a16ce9a662dd10e4b0470066f98
- WHY: pretrained VLM semantics do not by themselves supply the structured,
  spatially precise intermediate representation required for embodied control.
- HOW: Which2Act predicts a target-oriented visual latent, Where2Act predicts a
  2D affordance heatmap, and How2Act predicts 3D shape/layout cues; specialized
  Mixture-of-Transformer experts and a three-stage curriculum connect those
  targets to action generation.
- WHAT: the paper reports gains in simulation and real-world experiments. The
  repository contains model, training, and annotation-pipeline code, including
  `src/datasets/preprocessing/`, `make_att_2d_masks`, and its affordance
  annotation schema. The reported results remain unreproduced here.
- Difference from native pi0.5 SIF: Which2Act, Where2Act, and How2Act are three
  independently supervised decoders/targets, not five deterministic views of
  one categorical field.
- Reuse/reproduction status: the preprocessing and annotation schema may be
  reusable for a later experiment, but the checked README says prompts, data
  loaders, and some client components are not released. The implementation is
  based on a PyTorch pi0 path rather than native OpenPI/pi0.5, so the complete
  result is not directly reproducible from the public repository.

### SSI-Policy

- Title: *SSI-Policy: Learning Structured Scene Interfaces for
  Vision-Language Robotic Manipulation*
- Authors: Kaijun Wang, Zikai Ouyang, Xuping Wu, Jinyi Hong, Wei Pan,
  Haibo Lu, Jia Pan, Wei Zhang, and Linfang Zheng
- Year/status: 2026 arXiv preprint; accepted at IROS 2026
- Paper: https://arxiv.org/abs/2606.26800
- Code/project: no author project or repository was verified.
- WHY: low-data manipulation needs task-level semantics and explicit physical
  structure without depending on depth sensors or drifting video predictions.
- HOW: an RGB-only Structured Scene Interface jointly carries monocular depth
  features, language-grounded object layouts, and instruction-conditioned 2D
  motion trajectories, then decouples that perception interface from control.
- WHAT: with 10 demonstrations per task, the paper reports nearly a 15-point
  improvement over its selected prior-method comparator and performance
  competitive with 50-demonstration methods. These values are source-reported
  and unreproduced.
- Difference from native pi0.5 SIF: SSI is a newly retrieved unified
  structured-interface alternative, but depth, object layout, and trajectory
  cues remain separately encoded rather than deterministic operators over one
  categorical instance field.
- Reuse/reproduction status: without verified author code it is a conceptual
  equal-capacity control, not a reproducible implementation source.

### 3DVLA

- Title: *3DVLA: Enhancing Vision-Language-Action Models via 3D Spatial and
  Instance Understanding*
- Authors: Zhongyu Xia, Yousen Tang, Bingqing Wei, and Yongtao Wang
- Year/status: 2026 arXiv preprint
- Paper: https://arxiv.org/abs/2605.29416
- Code/project: no author project or repository was verified.
- WHY: VLA policies remain weak at multi-view 3D consistency, instance-level
  reasoning, and completion under occlusion.
- HOW: pervasive 3D feature encoding enforces multi-view consistency, high-level
  instance tokens provide instance awareness, and a retained masked 3D
  completion predictor reconstructs occluded visual tokens.
- WHAT: the paper reports consistent gains across integrated VLA baselines on
  LIBERO-Plus and RoboTwin 2.0. The gains are source-reported and unreproduced.
- Difference from native pi0.5 SIF: instance tokens and masked completion are
  separate modules, not a categorical partition whose probabilities uniquely
  determine SIF's five quantities.
- Reuse/reproduction status: no official implementation was found. A later
  occlusion study could test its 3D-supervision hypothesis only under a new
  matched protocol.

### LILAC

- Title: *LILAC: Language-Conditioned Object-Centric Optical Flow for
  Open-Loop Trajectory Generation*
- Authors: Motonari Kambara, Koki Seno, Tomoya Kaichi, Yanan Wang, and
  Komei Sugiura
- Year/status: 2026 arXiv preprint; accepted to IEEE RA-L
- Paper: https://arxiv.org/abs/2603.25481
- Project: https://lilac-75srg.kinsta.page/
- Code: no author repository was verified.
- WHY: object-motion prediction from an image needs explicit alignment between
  free-form language and the intended object flow.
- HOW: LILAC predicts language-conditioned object-centric 2D optical flow,
  strengthens instruction alignment with a semantic loss and cross-modal
  adapter, and converts the flow to an open-loop 6-DoF trajectory.
- WHAT: the paper reports improved flow quality and physical-manipulation task
  success over its comparison methods. Those results are source-reported and
  unreproduced.
- Difference from native pi0.5 SIF: LILAC is a dense-flow-to-open-loop-trajectory
  policy. It has no semantic instance competition, noisy-OR presence, tight box,
  pooled object feature, or temporal identity operator.
- Reuse/reproduction status: its motion-consistency idea may inform a later
  loss hypothesis, but no implementation was available to reuse.

### LIBERO-Occ

- Title: *LIBERO-Occ: Evaluating and Improving Vision-Language-Action Models
  under Scene-Induced Occlusion via Viewpoint Imagination*
- Authors: Taishan Li, Jiwen Zhang, Siyuan Wang, Xuanjing Huang, and
  Zhongyu Wei
- Year/status: 2026 arXiv preprint and public benchmark
- Paper: https://arxiv.org/abs/2606.10862
- Code/benchmark: https://github.com/litsh/Libero-Occ, MIT licensed
- Retrieval-time repository commit:
  https://github.com/litsh/Libero-Occ/commit/25cc040025c5001d75a5bfb3fd3bae1759d887b0
- WHY: standard LIBERO generally leaves relevant objects visible and therefore
  does not isolate partial observability from scene-induced occlusion.
- HOW: four occluded LIBERO suites vary occlusion type and severity; Viewpoint
  Imagination generates a complementary view and conditions action prediction
  on observed and imagined evidence without another deployment camera.
- WHAT: the paper reports large baseline degradation under occlusion and gains
  from Viewpoint Imagination. The repository includes BDDL/init assets,
  setup/evaluation scripts, and a UniVLA-derived VIM implementation. Reported
  performance is unreproduced here.
- Difference from native pi0.5 SIF: VIM is an input-completion system, not an
  object-instance field or native OpenPI representation.
- Reuse/reproduction status: the benchmark assets are directly useful for a
  later causal-identity/presence stress test. Its UniVLA-derived method is not a
  drop-in SIF component and cannot enter the current matched experiment.

### TAG

- Title: *TAG: Target-Agnostic Guidance for Stable Object-Centric Inference in
  Vision-Language-Action Models*
- Authors: Jiaying Zhou, Zhihao Zhan, Ruifeng Zhai, Qinhan Lyu, Hao Liu,
  Keze Wang, Liang Lin, and Guangrun Wang
- Year/status: 2026 arXiv preprint
- Paper: https://arxiv.org/abs/2603.24584
- Code/project: no author project or repository was verified.
- WHY: clutter failures often arise from instance-level grounding errors even
  when the generated motion itself is plausible.
- HOW: at inference time TAG contrasts actions predicted from the original
  observation and an object-erased observation, then uses their difference as
  a residual steering signal analogous to classifier-free guidance.
- WHAT: the paper reports pi0.5 improving from `81.4` to `87.2` on
  LIBERO-Plus. Both values are source-reported and unreproduced.
- Difference from native pi0.5 SIF: TAG is explicitly an inference residual
  around an existing policy. It adds no native object representation and is the
  kind of patch-style intervention excluded by this project's first-principles
  method boundary.
- Reuse/reproduction status: no code was verified, and its counterfactual
  residual would be a separate inference variable rather than SIF evidence.

### AC-VLA

- Title: *AC-VLA: Robust Out-of-Distribution Action Execution via
  Compositional Learning*
- Authors: Xiaojiang Peng, Kai Peng, Jie Lu, Zheng Lian, Zitong Yu, and
  Xiaobo Wang
- Year/status: 2026 arXiv preprint
- Paper: https://arxiv.org/abs/2607.15714
- Project: https://ac-vla.github.io/
- Code: no author repository was verified.
- WHY: holistic-trajectory overfitting and wrist-view texture shortcuts prevent
  recombination of familiar subskills under new spatial configurations.
- HOW: an LLM decomposes instructions, proprioceptive alignment supplies dense
  subtask supervision, mixed full/decomposed training teaches composition, and
  gripper-state-conditioned wrist masking forces global spatial grounding.
- WHAT: instantiated on pi0.5, the paper reports approximately 28 points of
  absolute improvement on compositional LIBERO-OOD while retaining near-perfect
  in-distribution performance. This is source-reported and unreproduced.
- Difference from native pi0.5 SIF: AC-VLA changes supervision, data mixing, and
  input masking, not the native object-relation representation. It neither
  defines nor tests the single categorical shared-source constraint.
- Reuse/reproduction status: the result reinforces that standard LIBERO is near
  saturation and that OOD evaluation matters, but without released code it is
  not reproducible here and cannot be combined with SIF without a new protocol.

## Bounded novelty conclusion

No novelty-changing source was found within the bounded query set. OA-WAM
addresses object slots plus explicit identity; OFlow addresses object-aware
future latents and action flow; PriorVLA provides a native-pi0.5 adaptation
comparator; and OptimusVLA overlays action priors and history on pi0.5. FoMoVLA
combines foresight with motion guidance, SSI-Policy provides a unified
structured scene interface, and AffordanceVLA provides a released
structured-intermediate pipeline in the second follow-up. These are descriptive
method groupings, not universal priority or quality rankings.

Each still makes a different factorization explicit: OA-WAM separates mutable
content, frozen identity address, and pose; OFlow and FoMoVLA predict future
features plus separate motion factors; PriorVLA and OptimusVLA preserve or
retrieve action priors; SSI-Policy carries separately encoded depth, layout,
and trajectory cues; and AffordanceVLA uses three supervised decoders. The other
records cover recurrent slots, external grounding, modular object policies,
history compression, latent memory, scene belief, 3D completion, binary mask
prediction, point/optical-flow correspondence, scene graphs, occlusion, or event
memory. None specifies one explicit background-plus-object categorical field as
the sole source of mask, presence, tight box, mass-normalized visual pool, and
causal temporal identity.

The bounded novelty statement in `sif_foundations.md` therefore remains valid
for the expanded corpus. This does not establish universal priority and must be
revisited if a later primary source documents the exact shared-source
constraint.

## Verification limits

- For the original eight records, Semantic Scholar exact matches verify that
  the records exist and that basic metadata agree; they do not validate method
  claims or reported performance. Neither group of nine follow-up records was
  assigned an unchecked Semantic Scholar status. Semantic Scholar returned
  HTTP 429 and the attempted OpenReview exact-note check returned a 403
  challenge during the second pass; those failures are recorded rather than
  replaced by inferred verification.
- In the original eight records, Embodied-SlotSSM and ConsisVLA-4D state
  peer-reviewed acceptances. In the first follow-up set, the checked primary
  records identify ControlVLA as CoRL 2025 and OptimusVLA as CVPR 2026. In the
  second follow-up set, the checked primary records identify SSI-Policy as IROS
  2026 and LILAC as accepted to IEEE RA-L. These are source acceptance claims,
  not independent venue verification; the other added papers were preprints at
  retrieval time.
- No training result, checkpoint, or rollout claim from these sources was
  reproduced. In particular, PriorVLA's reported `99.1%` versus its transcribed
  official OpenPI pi0.5 `96.9%` is not a matched retrain: PriorVLA did not
  retrain that comparator, while the referenced official model was itself
  fine-tuned for 30k steps. FoMoVLA, TAG, SSI-Policy, and AC-VLA numbers remain
  author-reported. None is a control for the preregistered paired `legacy_v1`
  versus `sif_v1` experiment.
- GitHub state is mutable. MaskWAM's README still says code is forthcoming
  while model and training files are present; Embodied-SlotSSM's available
  model repository calls itself unofficial; and OA-WAM, EvoScene-VLA, JOPAT,
  and OFlow had no verified author code link at retrieval time. OBEYED-VLA
  releases only its grounding module, LiLo-VLA releases only its benchmark,
  MemoryVLA++ links to the earlier MemoryVLA code, and the LaMem-VLA and
  TempoFit repositories were placeholders. PriorVLA says code is forthcoming,
  FoMoVLA releases only project-page assets, AffordanceVLA omits dependencies
  needed for complete reproduction, LIBERO-Occ provides benchmark and VIM
  assets, and no author code was verified for SSI-Policy, 3DVLA, LILAC, TAG, or
  AC-VLA.
- Search coverage is English-language and bounded to the listed databases,
  queries, date range, and retrieval date. It cannot support a universal
  absence claim.
