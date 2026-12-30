"""The three memory systems: working, episodic and semantic.

Human memory is not one store but several with different timescales and mechanisms:

  * **Working memory** -- a handful of items held *actively* for seconds via persistent
    recurrent firing. It is fast, volatile and tiny (Miller's "7 +/- 2"). Here it is a set
    of pattern slots, each with an activation that decays over time; an item is "forgotten"
    once its activation crosses zero (within ~30 s of simulation time, per the spec).

  * **Episodic memory** -- specific timestamped experiences. GENESIS delegates the actual
    storage to the hippocampus (pattern-separated snapshots); this class is the thin facade
    the rest of the brain talks to.

  * **Semantic memory** -- timeless, compressed *knowledge* distilled from many episodes.
    Stored as stable attractor prototypes in cortical columns. Built during sleep when a
    pattern that has recurred across episodes is abstracted into a single prototype and
    given a class id. These prototypes are what the decoder classifies against.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch

from .config import Config
from .hippocampus import Hippocampus, Episode
from . import utils


# ---------------------------------------------------------------------------
@dataclass
class WMSlot:
    pattern: torch.Tensor
    activation: float
    age: int = 0


class WorkingMemory:
    """Capacity-limited, decaying active store (7 +/- 2 items)."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.device = cfg.device
        self.slots: List[WMSlot] = []
        # Per-step decay so a freshly-stored item fades over ~30s of sim time.
        steps = max(1, cfg.working_memory_decay_steps)
        self.decay = float(0.01 ** (1.0 / steps))  # reaches ~1% after `steps`

    @torch.no_grad()
    def store(self, pattern: torch.Tensor, salience: float = 1.0) -> None:
        """Add/refresh a pattern in working memory, evicting the weakest if full."""
        pat = (pattern.to(self.device) > 0).float()
        # If very similar to an existing slot, refresh it rather than duplicate.
        for slot in self.slots:
            if utils.pattern_similarity(pat, slot.pattern) > 0.9:
                slot.activation = min(1.0, slot.activation + salience)
                slot.age = 0
                return
        slot = WMSlot(pattern=pat, activation=max(0.1, salience), age=0)
        if len(self.slots) >= self.cfg.working_memory_slots:
            # Evict the least active slot (capacity limit).
            weakest = min(range(len(self.slots)), key=lambda i: self.slots[i].activation)
            self.slots.pop(weakest)
        self.slots.append(slot)

    @torch.no_grad()
    def step(self) -> None:
        """Decay all slots one timestep; drop any that fall below threshold."""
        for slot in self.slots:
            slot.activation *= self.decay
            slot.age += 1
        self.slots = [s for s in self.slots if s.activation > 0.01]

    @torch.no_grad()
    def active_drive(self, n: int) -> torch.Tensor:
        """Sustained recurrent drive contributed by working-memory contents.

        Active WM items re-inject their pattern as weak current, modelling the persistent
        recurrent loops that keep an item "in mind".
        """
        drive = torch.zeros(n, device=self.device)
        for slot in self.slots:
            p = utils.resize_vector(slot.pattern, n, 0.0)
            drive += p * slot.activation * 0.1
        return drive

    @property
    def load(self) -> int:
        return len(self.slots)


# ---------------------------------------------------------------------------
@dataclass
class SemanticConcept:
    cid: int
    prototype: torch.Tensor    # cortical-space prototype (the attractor)
    support: int               # how many episodes contributed
    compression: float         # ratio of episodes compressed into this concept


class SemanticMemory:
    """Compressed attractor prototypes distilled from repeated episodes.

    The original implementation stored concepts as dense EMA'd cortical patterns — which
    blurred into each other because too many neurons co-activated (the "mushy L3" problem).

    Fix: **hard k-winners-take-all sparsification.** Every prototype is forced into a sparse
    binary code where only the top-k most active neurons are ON and the rest are OFF. This
    guarantees non-overlapping, crisp concept representations that L3 semantic novelty can
    actually discriminate. Matching uses sparse (Dice) similarity so shared zeros don't
    inflate scores.
    """

    # Fraction of neurons that stay ON in a concept prototype (hard sparsity).
    CONCEPT_SPARSITY = 0.08  # ~8% active -> ~80 of 1000 neurons

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.device = cfg.device
        self.concepts: Dict[int, SemanticConcept] = {}
        self._next_id = 0
        self.total_episodes_absorbed = 0

    @torch.no_grad()
    def _sparsify(self, pattern: torch.Tensor) -> torch.Tensor:
        """Force a pattern into a hard k-WTA sparse binary code.

        Only the top-k most active neurons survive; everything else is zeroed. This is the
        same mechanism the hippocampus uses for pattern separation — except here we apply
        it to *concepts*, guaranteeing each one is a crisp, distinct, non-overlapping code.
        """
        p = pattern.to(self.device).float()
        k = max(1, int(self.CONCEPT_SPARSITY * p.numel()))
        if p.numel() <= k:
            return (p > 0).float()
        topk = torch.topk(p.abs(), k).indices
        sparse = torch.zeros_like(p)
        sparse[topk] = 1.0
        return sparse

    @torch.no_grad()
    def consolidate(self, episodes: List[Episode]) -> int:
        """Distil a batch of (replayed) episodes into semantic concepts.

        Each episode's cortical pattern is sparsified (k-WTA) before matching and storage,
        so concepts are always crisp binary codes. Matching uses sparse (Dice) overlap —
        not pattern_similarity — so shared zeros don't inflate the score. Episodes that
        match an existing concept refine it; genuinely new patterns spawn a new concept.
        """
        created = 0
        for ep in episodes:
            self.total_episodes_absorbed += 1
            raw = self._sparsify(ep.raw)
            # Resize existing prototypes if the cortical dimensionality changed.
            for c in self.concepts.values():
                if c.prototype.numel() != raw.numel():
                    c.prototype = utils.resize_vector(c.prototype, raw.numel(), 0.0)
            # Find the most similar existing concept (in sparse-overlap space).
            best_id, best_sim = None, -1.0
            for cid, c in self.concepts.items():
                sim = utils.sparse_similarity(raw, c.prototype)
                if sim > best_sim:
                    best_sim, best_id = sim, cid
            if best_id is not None and best_sim > 0.3:
                # Merge: move the prototype toward this episode, then re-sparsify.
                c = self.concepts[best_id]
                blended = 0.85 * c.prototype + 0.15 * raw
                c.prototype = self._sparsify(blended)
                c.support += 1
                c.compression = c.support / max(1, len(self.concepts))
            else:
                # New concept — the episode represents genuinely new meaning.
                if len(self.concepts) < self.cfg.semantic_capacity:
                    # Decorrelate: suppress neurons already claimed by existing concepts
                    # so the new concept is forced into a distinct region of the code space.
                    if self.concepts:
                        used = torch.stack([c.prototype for c in self.concepts.values()]).sum(0)
                        raw = raw * (1.0 - 0.5 * used.clamp(0, 1))
                        raw = self._sparsify(raw)
                    cid = self._next_id
                    self._next_id += 1
                    self.concepts[cid] = SemanticConcept(
                        cid=cid, prototype=raw.clone(), support=1, compression=1.0
                    )
                    created += 1
        return created

    @torch.no_grad()
    def attractors(self) -> Dict[int, torch.Tensor]:
        """Return {class_id: prototype} for the decoder/classifier."""
        return {cid: c.prototype for cid, c in self.concepts.items()}

    @property
    def compression_ratio(self) -> float:
        """Episodes absorbed per concept -- higher means better abstraction."""
        if not self.concepts:
            return 0.0
        return self.total_episodes_absorbed / len(self.concepts)

    @property
    def size(self) -> int:
        return len(self.concepts)

    def state_dict(self) -> dict:
        return {
            "concepts": [
                (c.cid, c.prototype.cpu(), c.support, c.compression)
                for c in self.concepts.values()
            ],
            "next_id": self._next_id,
            "absorbed": self.total_episodes_absorbed,
        }

    def load_state_dict(self, sd: dict) -> None:
        self.concepts = {
            cid: SemanticConcept(cid, proto.to(self.device), sup, comp)
            for (cid, proto, sup, comp) in sd["concepts"]
        }
        self._next_id = sd["next_id"]
        self.total_episodes_absorbed = sd["absorbed"]


# ---------------------------------------------------------------------------
class MemorySystem:
    """Facade bundling working, episodic (hippocampus) and semantic memory."""

    def __init__(self, cfg: Config, hippocampus: Hippocampus):
        self.cfg = cfg
        self.working = WorkingMemory(cfg)
        self.episodic = hippocampus           # episodic storage lives in hippocampus
        self.semantic = SemanticMemory(cfg)

    @torch.no_grad()
    def update(self, cortical_pattern: torch.Tensor, timestamp: int, salience: float) -> None:
        """One-cycle memory update: refresh WM and store an episode if salient."""
        self.working.store(cortical_pattern, salience=salience)
        self.working.step()
        # Only commit episodes worth remembering (salient or surprising enough).
        if salience > 0.05:
            self.episodic.store(cortical_pattern, timestamp, salience)

    def utilisation(self) -> dict:
        return {
            "working": self.working.load,
            "working_capacity": self.cfg.working_memory_slots,
            "episodic": self.episodic.n_episodes,
            "semantic": self.semantic.size,
            "compression_ratio": round(self.semantic.compression_ratio, 3),
        }

    def state_dict(self) -> dict:
        return {"semantic": self.semantic.state_dict()}

    def load_state_dict(self, sd: dict) -> None:
        self.semantic.load_state_dict(sd["semantic"])
