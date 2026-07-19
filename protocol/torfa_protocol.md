# TORFA: Temporal Object-Relation Flow Adapter

## Objective

Transfer the object-relation inductive bias of SlotVLA to the native JAX/NNX
pi0.5 flow-matching model and test whether it improves LIBERO success over the
official pi0.5 LIBERO baseline under the same data, normalization, and rollout
protocol.

## First-principles hypothesis

The pi0.5 flow target is conditioned on a long sequence of dense image tokens.
Object identity and pairwise geometry are low-dimensional state variables that
should persist across frames. TORFA therefore computes a fixed-width structured
prefix from real visual evidence before the PaliGemma prefix, and lets the
action expert attend to that prefix through the existing flow-matching path.
The dense-fusion output projection is zero initialized, so the initial function
is exactly the pi0.5 baseline while gradients can open the structured path. The
action objective remains the official flow-matching objective.

## Model contract

- Backend: native JAX + Flax NNX only; no JAX/Torch checkpoint conversion.
- Structure: `Kperc=16` perception slots, task-conditioned selection of
  `Kact=8` action slots, and `R=8` relation tokens over `H=3` temporal frames.
  The selected slots and relations form 16 fixed structured tokens; shapes are
  static for JIT and checkpoint compatibility.
- Inputs: current and optional history/multi-view images, language tokens, and
  LIBERO+ object boxes, masks, and IDs when available.
- Loss: official pi0.5 flow-matching MSE plus the explicitly weighted
  structural terms in `torfa_stage_design.md`. No teacher residual penalty,
  action-token objective, or discrete-CE substitution is part of the method.
- Baseline path: disabled by default and behaviorally preserved.

## Gates

### G0: environment and protocol

Record git commit, dirty files, Python/JAX/Flax/Torch versions, GPU, and data
locations. The pre-existing `uv.lock` registry mirror edit is user-owned and
must remain uncommitted.

### G1: data and transport

- Build a lazy LIBERO+ HDF5 index without loading image arrays eagerly.
- Validate one indexed sample's image, action, box, mask, and object-ID schema.
- Make trusted `torch.load` behavior explicit (`weights_only=False` only for
  trusted local dataset metadata).
- Use an explicit websocket first-compile ping timeout suitable for JAX compile
  latency; do not hide failures with broad exception handling.

### G2: numerical/model smoke

On synthetic tensors and one real indexed sample, require finite outputs and
gradients for eager, `jax.jit`, and checkpoint load. Assert TORFA disabled is
baseline-compatible and zero-initialized residual is zero at initialization.

### G3: staged training and matched continuation

Use seed 42 and the frozen split/evaluation manifest in
`torfa_evaluation_protocol.md`. Stage 1 is promoted only by the preregistered
100-step and 1,000-step held-out gates. Stage 2 TORFA and the flow-only pi0.5
continuation use identical training demos, sample order, batch size, learning
rate schedule, shared trainable leaves, and number of steps. A failed gate is a
falsification signal, not a reason to change the metric after observing it.

### G4: LIBERO evaluation

Evaluate matched checkpoints on LIBERO-Goal, Object, Spatial, and Long. Persist
one JSONL record per rollout before aggregation. Superiority requires both an
aggregate TORFA success rate strictly above 96.85% and a strictly positive lower
bound of the paired 95% confidence interval against the matched flow-only
continuation. Otherwise report the gate as unresolved.

## Reproducibility

All commands, package versions, random seeds, data manifest hashes, and results
are appended to `protocol/research-log.md`. Interpretive claims remain hypotheses
until a gate produces empirical evidence.

## External references

- SlotVLA, "Towards Modeling of Object-Relation Representations in Robotic
  Manipulation", arXiv:2511.06754, 2025/2026.
- Physical Intelligence, OpenPI repository and pi0/p0.5 implementation:
  https://github.com/Physical-Intelligence/openpi
- Slot Attention, Locatello et al., NeurIPS 2020.
- Perceiver IO, Jaegle et al., ICML 2021.
