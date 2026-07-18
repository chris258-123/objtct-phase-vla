# OpenPI and pi0.5

- Source repository: https://github.com/Physical-Intelligence/openpi
- Repository metadata was checked through the GitHub API on 2026-07-19.
- Local implementation inspected: `src/openpi/models/pi0.py` uses a PaliGemma
  prefix, an action expert, and flow-matching squared error. `pi05=True` uses
  adaRMS timestep conditioning and discrete-state prompt handling.
- Relevance: TORFA is implemented as a native JAX/NNX prefix residual, leaving
  `embed_suffix`, the flow interpolation, and action sampling unchanged.
