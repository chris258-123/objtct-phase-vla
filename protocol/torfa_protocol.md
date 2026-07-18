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
The adapter is zero initialized, so the initial function is exactly the pi0.5
baseline; optimization follows a continuous homotopy instead of replacing the
action objective.

## Model contract

- Backend: native JAX + Flax NNX only; no JAX/Torch checkpoint conversion.
- Prefix: `K=8` object slots plus `R=8` directed relation tokens (`16` fixed
  structured tokens), with `H=3` temporal frames; shapes are static for JIT and
  checkpoint compatibility.
- Inputs: current and optional history/multi-view images, language tokens, and
  LIBERO+ object boxes, masks, and IDs when available.
- Loss: official pi0.5 flow-matching MSE, plus a teacher-preserving residual
  penalty during warmup. No action-token or discrete-CE substitution.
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

### G3: pilot experiment

Run a deterministic 1k-step pilot when resources permit. Log train loss,
validation flow loss, adapter norm, throughput, and checkpoint path. Compare
against a matched pi0.5 baseline pilot before making claims.

### G4: LIBERO evaluation

Evaluate the same checkpoint protocol and seeds on LIBERO-Goal, Object, Spatial,
and Long. Report per-task success, aggregate mean, confidence intervals, and
compute cost. A claim of improvement requires a matched baseline and a positive
aggregate difference; otherwise report the gate as unresolved.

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
