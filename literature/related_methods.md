# Related Structured and Temporal VLA Methods

Retrieval date: 2026-07-19. Paper links point to author-posted arXiv records;
repository links are included only when an author or project explicitly
identifies them. Reported numbers remain source claims until reproduced.

## Verified source facts

### TriRelVLA

- Sources: https://arxiv.org/abs/2605.05714v1
- Open-source status: no author code or project link was present in the v1
  paper at retrieval time.
- Method: constructs explicit object, hand, and task primitives; task-guided
  cross-attention forms graph nodes; a relation-aware graph transformer updates
  pairwise structure; a compact relation bottleneck conditions action tokens.
- Training: Qwen3-4B with SigLIP and DINOv2/VGGT uses three stages: OXE
  vision-action alignment, DROID relational learning with object/hand masks,
  then LIBERO and the authors' CSOT-Bench fine-tuning. The paper reports 97.6%
  on standard fine-tuned LIBERO and uses CSOT-Bench for key generalization
  ablations.
- Comparison boundary: this is a three-stage, mask-supervised Qwen/OpenVLA-like
  system, not pi0.5. CSOT-Bench zero-shot results and its scene/object/task
  splits are not measurements on the frozen TORFA protocol.

### Oat-VLA

- Sources: https://arxiv.org/abs/2509.23655v1
- Open-source status: no author code link was present in the paper at retrieval
  time.
- Method: FT-Dinosaur masks pool original DINOv2+SigLIP patch features into
  seven object tokens; a separately trained Faster R-CNN localizes a 3x3 patch
  grid around the gripper, adding nine high-resolution agent tokens. Thus 16
  tokens replace OpenVLA's 256 visual tokens.
- Evidence: on standard LIBERO, the paper reports more than 2x faster
  convergence than OpenVLA. Its ablation rises from 61.3% with object tokens
  alone to 77.1% with object and agent tokens. The paper selects suite-specific
  checkpoints following OpenVLA and reports single-seed results for several
  appendix ablations.
- Limits: three separate models are used, only single-arm pick-and-place is
  tested, and batch-one inference is not faster on the tested hardware.
- Comparison boundary: the backbone is autoregressive OpenVLA, not pi0.5; the
  data are standard LIBERO without SlotVLA's LIBERO+ structural labels, and the
  checkpoint-selection protocol differs from TORFA's fixed final checkpoint.

### TFP

- Sources: https://arxiv.org/abs/2607.08283v2 and
  https://github.com/Mirage415/TFP-Temporally-conditioned-Memory-Fusion-Policies-for-Visuomotor-Learning
- Method: maintains a 256-dimensional episode-local task-progress belief with
  Liquid Time-Constant dynamics and injects it through AdaLN into a pi0.5
  flow-matching action decoder. Episode-aware temporal batching preserves
  state continuity, and elapsed time conditions irregular policy queries.
- Evidence: same-backbone experiments report 1,937/2,000 (96.85%) for reactive
  pi0.5 and 1,975/2,000 (98.75%) for TFP on standard LIBERO. The source gives
  an approximate independent two-proportion difference interval of
  [+0.99, +2.81] percentage points and reports 92.4% to 97.0% on LIBERO-Long.
- Limits: the largest run used truncation K=8, batch 128, more than 100 GB GPU
  memory, and about 80 hours on four H200 GPUs; hardware tests cover tabletop
  single-arm tasks.
- Comparison boundary: TFP's `LIBERO-plus` is the visual-perturbation robustness
  benchmark (noise, lighting, background), not SlotVLA's annotation-enriched
  `LIBERO+`. Its interval is not the paired bootstrap/McNemar analysis frozen
  for TORFA, so TFP is an important external reference but not a matched
  acceptance control.

### HAMLET

- Sources: https://arxiv.org/abs/2510.00695v3,
  https://myungkyukoo.github.io/hamlet/, and
  https://github.com/myungkyuKoo/HAMLET-Isaac-GR00T
- Method: time-contrastive pretraining initializes moment tokens that summarize
  each frame; a shallow block-causal Transformer consolidates recent moment
  tokens and conditions the action head.
- Evidence: on GR00T N1.5, the paper reports 95.6% to 97.6% on standard LIBERO,
  while naive multi-frame input reaches 86.8%. The paper also reports large
  gains on custom history-dependent real-robot tasks.
- Limits: time-contrastive initialization adds training cost, and the paper
  notes that the design may not transfer directly to autoregressive VLAs.
- Comparison boundary: HAMLET evaluates GR00T/CogACT/OpenVLA-family backbones
  and different training recipes. It does not test the native pi0.5 model or
  TORFA's annotation split and paired rollout protocol.

### muVLA

- Sources: https://arxiv.org/abs/2606.12497v1,
  https://avanturist322.github.io/mu-vla/, and
  https://github.com/CognitiveAISystems/muVLA (code was still marked
  forthcoming at retrieval time)
- Method: isolates recurrence by carrying learnable memory tokens inside
  OpenVLA-OFT self-attention and training temporally ordered episodes with
  truncated backpropagation through time, without auxiliary losses.
- Evidence: on five MIKASA-Robo training tasks, the strongest setting reports
  0.42 to 0.84. On standard LIBERO it reports 96.2%, versus 97.1% for the
  memoryless OpenVLA-OFT row; the paper treats this as broadly benign rather
  than a universal gain. Held-out tasks with a different memory structure stay
  near baseline.
- Limits: TBPTT does not span whole episodes, recurrence is added only during
  rank-32 LoRA fine-tuning, and the work is framed as a controlled isolation
  study rather than an upper bound on memory systems.
- Comparison boundary: the backbone, action head, and MIKASA training mixture
  differ from pi0.5 and the frozen TORFA experiment.

### MemoryVLA

- Sources: https://arxiv.org/abs/2508.19236v2,
  https://shihao1895.github.io/MemoryVLA, and
  https://github.com/shihao1895/MemoryVLA
- Method: a 7B Prismatic VLM forms current perceptual and cognitive working
  memory; it retrieves from, fuses with, and consolidates a long-term
  Perceptual-Cognitive Memory Bank; a roughly 300M-parameter diffusion action
  expert consumes the result.
- Evidence: the paper reports 96.5% across five standard LIBERO suites using
  50 demonstrations per task and 50 trials per task. Separate models are
  trained for Spatial, Object, and Goal, Long-10/Long-90 are trained jointly,
  and best validation checkpoints are reported.
- Comparison boundary: this is a Prismatic/diffusion system, not pi0.5. Its
  reported pi0 comparator comes from a third-party reproduction, and selecting
  best validation checkpoints differs from TORFA's fresh fixed-step runs.

### Present but Not Remembered

- Sources: https://arxiv.org/abs/2607.03372v1
- Open-source status: no author repository link was present in the v1 paper at
  retrieval time; the reproducibility statement describes released scripts and
  environment specifications without giving a repository URL.
- Method/evidence: a training-free audit applies residualized linear probing,
  causal interchange, attention knockout, and state injection to frozen
  Octo-Small/Base and CronusVLA. Past-frame content remains decodable, but
  history-unique information is near zero; Octo uses history mainly as a
  fallback under severe occlusion, while CronusVLA shows a standing-use regime.
- Limits: the study is open-loop on about 250 hashed BridgeData V2 pairs, two
  architecture families, and a single consumer GPU. It explicitly does not
  claim closed-loop performance improvement.
- Comparison boundary: this is a mechanistic diagnosis of frozen Octo/Cronus
  checkpoints, not a pi0.5 training or LIBERO rollout result.

### Sparse2Act

- Sources: https://arxiv.org/abs/2606.12759v1,
  https://sparse2act.github.io/Sparse2Act/, and
  https://github.com/Sparse2Act/Sparse2Act
- Method: masked sparse point-cloud tokens are pretrained to align with
  task-space end-effector motion; only the 3D encoder initialization transfers
  into a downstream policy, which may keep a different action parameterization.
- Evidence: the paper reports 86.9% on LIBERO-10 after 500 fine-tuning steps,
  73.4% for LIBERO-to-Meta-World transfer, and 72.5% across four real tasks.
  Simulation uses one training seed and three evaluation seeds.
- Limits: current-frame point clouds, no language or multi-frame context, one
  real platform, and four real tasks.
- Comparison boundary: Sparse2Act is a DP3-style sparse 3D representation
  study, not a VLA or pi0.5 policy; its 500-step LIBERO-10 number cannot be
  compared with TORFA's 30,000-step, 40-task paired rollout protocol.

## TORFA hypotheses, not source facts

1. Typed hand/task nodes should be tested only if object-object relations learn
   but contact or cross-task errors remain. A matched typed-edge ablation can
   falsify the TriRel/Oat-inspired hypothesis.
2. Episode-level, event-sensitive belief is orthogonal to three-frame object
   tracking. It becomes a new hypothesis only if Long/occlusion failures remain
   after the frozen TORFA gates; compare LTC belief with an equal-capacity fixed
   recurrent carry rather than adding memory without a control.
3. Temporal slots count as action memory only if they retain information unique
   to the past and donor-history intervention causally changes actions. HAMLET
   and Present but Not Remembered motivate these diagnostics; they do not prove
   TORFA currently satisfies them.
4. Action-aligned 3D should be considered only if failure stratification shows
   depth ambiguity, near-miss, or precise-placement errors. Otherwise the
   Sparse2Act result does not justify expanding the current 2D method.
5. None of these sources requires changing the preregistered Stage-1 gates or
   the current implementation before measurement. Any adopted extension is a
   new, separately preregistered hypothesis.
