"""Utility helpers shared across GENESIS.

Contains: deterministic seeding, small-world (Watts-Strogatz) topology construction,
spike-pattern similarity / hashing, safe tensor resizing (for neurogenesis & pruning),
spike-pattern entropy, exponential moving averages and lightweight logging.

All tensor operations run under the global no-grad policy enforced in ``neuron.py`` /
``synapse.py`` -- nothing here ever touches autograd.
"""

from __future__ import annotations

import logging
import math
import random
import time
from typing import Iterable, Optional

import networkx as nx
import numpy as np
import torch


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------
def seed_everything(seed: int) -> None:
    """Seed python, numpy and torch RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Topology
# ---------------------------------------------------------------------------
def small_world_mask(
    n: int,
    sparsity: float,
    rewire_p: float = 0.1,
    seed: Optional[int] = None,
    device: str = "cpu",
) -> torch.Tensor:
    """Build a small-world adjacency mask for ``n`` neurons.

    Real cortex is *not* fully connected: it is clustered (neighbours wire to
    neighbours) with a few sparse long-range links. The Watts-Strogatz model captures
    exactly this: start from a ring lattice (local clustering) then randomly rewire a
    fraction of edges to create long-range shortcuts (short path length).

    Returns a boolean ``[n, n]`` tensor where ``mask[i, j]`` means a synapse runs from
    pre-neuron ``j`` to post-neuron ``i``. The diagonal (self-connections) is False.
    """
    if n < 2:
        return torch.zeros((n, n), dtype=torch.bool, device=device)

    # Average degree implied by the requested sparsity.
    k = max(2, int(round(sparsity * n)))
    k = min(k, n - 1)
    if k % 2 == 1:  # Watts-Strogatz needs an even k
        k += 1
    k = min(k, n - 1 if (n - 1) % 2 == 0 else n - 2)
    k = max(k, 2)

    g = nx.watts_strogatz_graph(n, k, rewire_p, seed=seed)
    mask = torch.zeros((n, n), dtype=torch.bool, device=device)
    edges = np.array(g.edges(), dtype=np.int64)
    if len(edges):
        i = torch.from_numpy(edges[:, 0])
        j = torch.from_numpy(edges[:, 1])
        # Make the synapse directed both ways (cortical connections are reciprocal-ish).
        mask[i, j] = True
        mask[j, i] = True
    mask.fill_diagonal_(False)
    return mask


def topology_to_graph(mask: torch.Tensor, max_nodes: int = 200) -> nx.Graph:
    """Convert an adjacency mask into a networkx graph (decimated for plotting)."""
    n = mask.shape[0]
    step = max(1, n // max_nodes)
    idx = list(range(0, n, step))
    sub = mask[idx][:, idx].cpu().numpy()
    g = nx.from_numpy_array(sub)
    return g


# ---------------------------------------------------------------------------
# Spike-pattern operations
# ---------------------------------------------------------------------------
def cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    """Cosine similarity between two flat vectors (0 if either is empty/zero).

    Patterns captured at different points in the brain's life can have different lengths
    (the network grows/shrinks), so we compare over their common prefix -- the same
    convention used by ``hamming_similarity``.
    """
    a = a.flatten().float()
    b = b.flatten().float()
    n = min(a.numel(), b.numel())
    if n == 0:
        return 0.0
    a = a[:n]
    b = b[:n]
    na = a.norm()
    nb = b.norm()
    if na.item() == 0.0 or nb.item() == 0.0:
        return 0.0
    return float(torch.dot(a, b) / (na * nb))


def hamming_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    """Fraction of matching bits between two binary spike vectors."""
    a = (a.flatten() > 0)
    b = (b.flatten() > 0)
    n = min(a.numel(), b.numel())
    if n == 0:
        return 0.0
    return float((a[:n] == b[:n]).float().mean())


def pattern_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    """Blend of cosine and Hamming similarity -- robust for spike patterns."""
    return 0.5 * cosine_similarity(a, b) + 0.5 * hamming_similarity(a, b)


def sparse_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    """Overlap (Sorensen-Dice) similarity for SPARSE binary codes.

    Hamming similarity is the wrong tool for sparse k-winners-take-all codes: when only
    ~8% of bits are active, two *unrelated* codes still match on ~85% of bits (the shared
    zeros), so everything looks similar and novelty collapses to zero. Dice overlap counts
    only the *active* bits: ``2|A&B| / (|A|+|B|)``. It is 1.0 for identical active sets and
    0.0 for disjoint ones, regardless of how sparse the code is -- exactly what novelty and
    content-addressable recall over hippocampal codes need.
    """
    a = (a.flatten() > 0).float()
    b = (b.flatten() > 0).float()
    n = min(a.numel(), b.numel())
    if n == 0:
        return 0.0
    a, b = a[:n], b[:n]
    inter = float((a * b).sum())
    denom = float(a.sum() + b.sum())
    if denom == 0.0:
        return 0.0
    return 2.0 * inter / denom


def pattern_hash(pattern: torch.Tensor, bits: int = 64) -> int:
    """Locality-sensitive-ish hash of a spike pattern for fast bucketing.

    Projects the (binary) pattern onto ``bits`` fixed random hyperplanes and packs the
    signs into an integer. Similar patterns tend to share hash bits.
    """
    v = pattern.flatten().float()
    if v.numel() == 0:
        return 0
    g = torch.Generator(device="cpu").manual_seed(1234)
    proj = torch.randn(bits, v.numel(), generator=g)
    signs = (proj @ v.cpu()) > 0
    h = 0
    for bit in signs.tolist():
        h = (h << 1) | int(bit)
    return h


def spike_entropy(pattern: torch.Tensor) -> float:
    """Shannon entropy (bits) of the active-fraction of a spike pattern.

    Low entropy = a sharp, confident, structured pattern. High entropy = diffuse,
    "confused" activity. Used by the metacognitive monitor to detect confusion.
    """
    p = float((pattern.flatten() > 0).float().mean())
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return float(-(p * math.log2(p) + (1 - p) * math.log2(1 - p)))


# ---------------------------------------------------------------------------
# Dynamic tensor resizing (neurogenesis / pruning support)
# ---------------------------------------------------------------------------
def resize_vector(
    v: torch.Tensor, new_n: int, fill: float = 0.0
) -> torch.Tensor:
    """Grow or shrink a 1-D tensor, preserving existing values."""
    old_n = v.shape[0]
    if new_n == old_n:
        return v
    if new_n < old_n:
        return v[:new_n].clone()
    pad = torch.full((new_n - old_n,), fill, dtype=v.dtype, device=v.device)
    return torch.cat([v, pad], dim=0)


def resize_matrix(
    m: torch.Tensor, new_n: int, fill: float = 0.0
) -> torch.Tensor:
    """Grow or shrink a square 2-D tensor, preserving the existing top-left block."""
    old_n = m.shape[0]
    if new_n == old_n:
        return m
    out = torch.full((new_n, new_n), fill, dtype=m.dtype, device=m.device)
    keep = min(old_n, new_n)
    out[:keep, :keep] = m[:keep, :keep]
    return out


def select_indices(v: torch.Tensor, keep_idx: torch.Tensor) -> torch.Tensor:
    """Keep only the given indices of a 1-D tensor (used when removing neurons)."""
    return v.index_select(0, keep_idx).clone()


def select_indices_matrix(m: torch.Tensor, keep_idx: torch.Tensor) -> torch.Tensor:
    """Keep the given rows AND columns of a square matrix."""
    return m.index_select(0, keep_idx).index_select(1, keep_idx).clone()


# ---------------------------------------------------------------------------
# Running statistics
# ---------------------------------------------------------------------------
class EMA:
    """Exponential moving average with bias correction on the first sample."""

    def __init__(self, alpha: float = 0.05):
        self.alpha = alpha
        self.value: Optional[float] = None

    def update(self, x: float) -> float:
        if self.value is None:
            self.value = float(x)
        else:
            self.value = (1 - self.alpha) * self.value + self.alpha * float(x)
        return self.value

    def get(self) -> float:
        return 0.0 if self.value is None else self.value


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
def get_logger(name: str = "genesis", log_path: Optional[str] = None) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    # Each named logger owns its handlers; don't also propagate to ancestor loggers,
    # otherwise child records (e.g. "genesis.metrics") would be printed twice -- once by
    # the child handler and once by the inherited "genesis" handler.
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_path:
        fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


class Timer:
    """Tiny context-manager timer for profiling hot loops."""

    def __init__(self):
        self.elapsed = 0.0

    def __enter__(self):
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self._t0
