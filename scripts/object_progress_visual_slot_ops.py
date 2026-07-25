"""Pure NumPy patch pooling for independent learned proposal sets."""

from __future__ import annotations

import numpy as np

GRID_SIZE = 16
FEATURE_DIM = 2048
MAX_PROPOSALS = 16


def pool_proposals(tokens: np.ndarray, geometry: np.ndarray, proposal_mask: np.ndarray) -> np.ndarray:
    batch, token_count, feature_dim = tokens.shape
    if token_count != GRID_SIZE * GRID_SIZE or feature_dim != FEATURE_DIM:
        raise ValueError(f"Unexpected token shape {tokens.shape}")
    if geometry.shape != (batch, MAX_PROPOSALS, 8):
        raise ValueError(f"Unexpected geometry shape {geometry.shape}")
    if proposal_mask.shape != (batch, MAX_PROPOSALS):
        raise ValueError(f"Unexpected proposal mask shape {proposal_mask.shape}")
    grid = tokens.reshape(batch, GRID_SIZE, GRID_SIZE, FEATURE_DIM).astype(np.float32)
    pooled = np.zeros((batch, MAX_PROPOSALS, FEATURE_DIM), dtype=np.float32)
    for batch_index in range(batch):
        for slot in np.flatnonzero(proposal_mask[batch_index]):
            cx, cy, width, height = geometry[batch_index, slot, :4]
            x0 = max(0, min(GRID_SIZE - 1, int(np.floor((cx - width / 2) * GRID_SIZE))))
            x1 = max(x0 + 1, min(GRID_SIZE, int(np.ceil((cx + width / 2) * GRID_SIZE))))
            y0 = max(0, min(GRID_SIZE - 1, int(np.floor((cy - height / 2) * GRID_SIZE))))
            y1 = max(y0 + 1, min(GRID_SIZE, int(np.ceil((cy + height / 2) * GRID_SIZE))))
            pooled[batch_index, slot] = grid[batch_index, y0:y1, x0:x1].mean(axis=(0, 1))
    return pooled
