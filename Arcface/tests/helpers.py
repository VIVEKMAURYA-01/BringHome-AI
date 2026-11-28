"""
Shared test helpers for ArcFace fine-tuning v3 test suite.
"""

import numpy as np
import torch
import torch.nn.functional as F


def make_random_normalized_embeddings(n: int, dim: int = 512) -> np.ndarray:
    """
    Returns an np.ndarray of shape (n, dim) where each row is a unit-norm vector.
    Uses a fixed seed (42) for reproducibility.
    """
    rng = np.random.default_rng(42)
    raw = rng.standard_normal((n, dim)).astype(np.float32)
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    return raw / norms


def make_backbone_stub(batch_size: int, emb_dim: int = 512) -> torch.Tensor:
    """
    Returns a batch of L2-normalized embeddings as a torch.Tensor of shape
    (batch_size, emb_dim), mimicking the output of Backbone.forward().
    """
    return F.normalize(torch.randn(batch_size, emb_dim), dim=1)


def make_same_diff_sims(
    n_same: int, n_diff: int, seed: int = 0
) -> tuple[list[float], list[float]]:
    """
    Returns (same_sims, diff_sims):
      - same_sims: n_same floats drawn uniformly from [0.5, 1.0]
      - diff_sims: n_diff floats drawn uniformly from [-0.5, 0.5]
    Uses numpy rng with the given seed for reproducibility.
    """
    rng = np.random.default_rng(seed)
    same_sims: list[float] = rng.uniform(0.5, 1.0, size=n_same).tolist()
    diff_sims: list[float] = rng.uniform(-0.5, 0.5, size=n_diff).tolist()
    return same_sims, diff_sims
