"""Layer 4 -- Hippocampal loop: pattern separation/completion and episodic storage.

The hippocampus is the brain's rapid memory indexer. Two complementary computations define
it:

  * **Pattern separation** (dentate gyrus): map similar inputs to *more distinct* internal
    codes, so that overlapping experiences don't interfere. We implement it as a sparse,
    random expansion + k-winners-take-all: project the input through a fixed random matrix
    into a higher-dimensional sparse code where only the top-k units are active. Small
    input differences get amplified into different active sets.

  * **Pattern completion** (CA3): recall a full stored pattern from a partial/noisy cue, via
    attractor dynamics. We implement it as nearest-stored-pattern retrieval followed by a
    blend toward that stored pattern -- a one-shot attractor.

On top of these sit the **episodic store** (timestamped full spike-pattern snapshots, with
content-addressable retrieval by similarity) and a **replay buffer** that the sleep phase
samples from to consolidate memories into cortical semantic memory.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Tuple

import torch

from .config import Config
from . import utils


@dataclass
class Episode:
    timestamp: int
    pattern: torch.Tensor      # the separated hippocampal code
    raw: torch.Tensor          # the original cortical spike pattern
    salience: float            # curiosity at encoding time (drives replay priority)
    recall_count: int = 0


class Hippocampus:
    """Pattern separation/completion + episodic memory + replay buffer."""

    def __init__(self, cfg: Config, n_input: int, code_size: int = 512, k_active: int = 40):
        self.cfg = cfg
        self.device = cfg.device
        self.n_input = n_input
        self.code_size = code_size
        self.k_active = k_active

        # Fixed random expansion matrix for pattern separation (not learned -- like the
        # fixed mossy-fibre projection into the dentate gyrus).
        g = torch.Generator(device="cpu").manual_seed(cfg.seed + 99)
        self.proj = torch.randn(code_size, n_input, generator=g).to(self.device)

        self.episodes: Deque[Episode] = deque(maxlen=cfg.episodic_capacity)
        self.replay_buffer: Deque[Episode] = deque(maxlen=cfg.episodic_capacity)

    # ------------------------------------------------------------------
    @torch.no_grad()
    def separate(self, pattern: torch.Tensor) -> torch.Tensor:
        """Pattern separation: sparse high-dim code via random projection + k-WTA."""
        p = utils.resize_vector(pattern.to(self.device).float(), self.n_input, 0.0)
        proj = self.proj @ p
        # k-winners-take-all -> sparse, decorrelated code.
        code = torch.zeros(self.code_size, device=self.device)
        if proj.numel() and self.k_active > 0:
            k = min(self.k_active, proj.numel())
            topk = torch.topk(proj, k).indices
            code[topk] = 1.0
        return code

    @torch.no_grad()
    def complete(self, cue: torch.Tensor) -> Tuple[Optional[Episode], float]:
        """Pattern completion: retrieve the stored episode closest to ``cue``."""
        if not self.episodes:
            return None, 0.0
        cue_code = self.separate(cue)
        best, best_sim = None, -1.0
        for ep in self.episodes:
            sim = utils.pattern_similarity(cue_code, ep.pattern)
            if sim > best_sim:
                best_sim, best = sim, ep
        if best is not None:
            best.recall_count += 1
        return best, max(0.0, best_sim)

    # ------------------------------------------------------------------
    @torch.no_grad()
    def store(self, cortical_pattern: torch.Tensor, timestamp: int, salience: float) -> Episode:
        """Encode and store a full spike-pattern snapshot as an episode."""
        code = self.separate(cortical_pattern)
        ep = Episode(
            timestamp=timestamp,
            pattern=code,
            raw=(cortical_pattern.to(self.device) > 0).float(),
            salience=float(salience),
        )
        self.episodes.append(ep)
        self.replay_buffer.append(ep)
        return ep

    @torch.no_grad()
    def retrieve(self, cue: torch.Tensor, top_k: int = 1) -> List[Tuple[Episode, float]]:
        """Content-addressable retrieval: the ``top_k`` episodes most similar to ``cue``."""
        if not self.episodes:
            return []
        cue_code = self.separate(cue)
        scored = [
            (ep, utils.pattern_similarity(cue_code, ep.pattern)) for ep in self.episodes
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    @torch.no_grad()
    def sample_replay(self, count: int) -> List[Episode]:
        """Sample episodes for sleep replay, prioritising salient ones.

        Real hippocampal replay over-represents rewarding / surprising experiences. We
        bias sampling by salience while keeping some randomness for coverage.
        """
        if not self.replay_buffer:
            return []
        eps = list(self.replay_buffer)
        weights = torch.tensor([e.salience + 0.01 for e in eps])
        probs = weights / weights.sum()
        idx = torch.multinomial(probs, min(count, len(eps)), replacement=len(eps) < count)
        return [eps[i] for i in idx.tolist()]

    # ------------------------------------------------------------------
    @torch.no_grad()
    def grow(self, new_n_input: int) -> None:
        """Resize the input projection if cortical input dimensionality changes."""
        if new_n_input == self.n_input:
            return
        g = torch.Generator(device="cpu").manual_seed(self.cfg.seed + 99 + new_n_input)
        new_proj = torch.randn(self.code_size, new_n_input, generator=g).to(self.device)
        keep = min(self.n_input, new_n_input)
        new_proj[:, :keep] = self.proj[:, :keep]
        self.proj = new_proj
        self.n_input = new_n_input

    @property
    def n_episodes(self) -> int:
        return len(self.episodes)

    def state_dict(self) -> dict:
        return {
            "proj": self.proj.cpu(),
            "n_input": self.n_input,
            "episodes": [
                (e.timestamp, e.pattern.cpu(), e.raw.cpu(), e.salience, e.recall_count)
                for e in self.episodes
            ],
        }

    def load_state_dict(self, sd: dict) -> None:
        self.proj = sd["proj"].to(self.device)
        self.n_input = sd["n_input"]
        self.episodes.clear()
        self.replay_buffer.clear()
        for ts, pat, raw, sal, rc in sd["episodes"]:
            ep = Episode(ts, pat.to(self.device), raw.to(self.device), sal, rc)
            self.episodes.append(ep)
            self.replay_buffer.append(ep)
