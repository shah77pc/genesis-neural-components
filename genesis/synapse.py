"""Synaptic plasticity: STDP, Hebbian and homeostatic learning.

This is where GENESIS *learns* -- and it does so with biology, never backpropagation.

The synapse matrix ``W[i, j]`` is the weight of the connection from pre-neuron ``j`` to
post-neuron ``i``. Only synapses allowed by the adjacency ``mask`` carry weight; the rest
are held at zero. Weights are bounded in ``[0, 1]``.

Three rules cooperate:

1. **Spike-Timing-Dependent Plasticity (STDP)** -- the primary rule. We use the standard
   *online* trace formulation rather than storing full spike histories:

       * each neuron keeps a pre-synaptic trace ``x`` and post-synaptic trace ``y`` that
         jump on a spike and decay exponentially;
       * when a post neuron fires, we *potentiate* (LTP) synapses from recently-active
         pre neurons -> "pre before post strengthens";
       * when a pre neuron fires, we *depress* (LTD) synapses onto recently-active post
         neurons -> "post before pre weakens".

   This is exactly the asymmetric STDP window measured in real cortex and hippocampus.

2. **Hebbian** -- a weak secondary "fire together, wire together" correlation term that
   stabilises co-active assemblies.

3. **Homeostatic plasticity (synaptic scaling)** -- multiplicatively nudges each neuron's
   incoming weights so its long-run firing rate approaches a target. This is the brake
   that prevents runaway excitation (a network with only STDP+Hebbian explodes).

A modulatory ``lr_gain`` (driven by prediction error / curiosity / metacognition) scales
the plastic updates each cycle -- surprising, novel input is learned faster.
"""

from __future__ import annotations

from typing import Optional

import torch

from .config import Config
from . import utils


class SynapticMatrix:
    """Dense weight matrix masked by a small-world adjacency mask, with plasticity."""

    def __init__(self, n: int, cfg: Config, mask: Optional[torch.Tensor] = None):
        self.cfg = cfg
        self.device = cfg.device
        self.n = n

        if mask is None:
            mask = utils.small_world_mask(
                n, cfg.connection_sparsity, rewire_p=0.1, seed=cfg.seed, device=self.device
            )
        self.mask = mask.to(self.device)

        # Random initial weights in [0, w0], only where a synapse exists.
        g = torch.Generator(device="cpu").manual_seed(cfg.seed + 7)
        w = torch.rand((n, n), generator=g).to(self.device) * 0.5
        self.w = w * self.mask.float()

        # Eligibility traces (one per neuron, reused as pre and post).
        self.pre_trace = torch.zeros(n, device=self.device)
        self.post_trace = torch.zeros(n, device=self.device)

        # How recently each synapse was used (for disuse-based pruning).
        self.last_used = torch.zeros((n, n), device=self.device)
        self.age = 0

        self._decay_pre = float(torch.exp(torch.tensor(-1.0 / cfg.stdp_tau_pre)))
        self._decay_post = float(torch.exp(torch.tensor(-1.0 / cfg.stdp_tau_post)))

        # THREE-FACTOR LEARNING: eligibility trace for dopamine-gated STDP.
        # STDP computes *candidate* weight changes, but instead of applying them
        # immediately, they accumulate in a slow eligibility trace. A global "dopamine"
        # signal (prediction error / reward) then decides which changes are consolidated.
        # This is how brains bridge temporal credit assignment: "I did something 200ms ago
        # and only now got feedback that it was good/bad."
        self.eligibility = torch.zeros((n, n), device=self.device)
        self._elig_decay = 0.95  # slow decay over ~20 timesteps (much longer than STDP traces)

    # ------------------------------------------------------------------
    # Forward pass: synaptic current onto each post neuron.
    # ------------------------------------------------------------------
    @torch.no_grad()
    def propagate(self, pre_spikes: torch.Tensor) -> torch.Tensor:
        """Return the synaptic current ``W @ s`` flowing into each post neuron."""
        return self.w @ pre_spikes.to(self.device)

    # ------------------------------------------------------------------
    # Plasticity
    # ------------------------------------------------------------------
    @torch.no_grad()
    def update_traces(self, spikes: torch.Tensor) -> None:
        """Decay traces and add the current spikes (jump-and-decay eligibility)."""
        s = spikes.to(self.device)
        self.pre_trace = self.pre_trace * self._decay_pre + s
        self.post_trace = self.post_trace * self._decay_post + s

    @torch.no_grad()
    def stdp(self, spikes: torch.Tensor, lr_gain: float = 1.0) -> None:
        """Three-factor STDP: compute timing-dependent candidate changes, accumulate them
        in the eligibility trace, and apply a *fraction* immediately (so pure STDP still
        works) while the rest waits for a dopamine signal.

        This is the real brain's solution to temporal credit assignment: STDP marks *which*
        synapses were recently co-active (the eligibility trace), and a later global
        neuromodulator (dopamine = prediction error / reward) decides which of those changes
        are consolidated. Without dopamine, eligible changes slowly decay away — you forget
        what wasn't reinforced.

        The split: 30% of the STDP update applies immediately (unsupervised structure
        learning — the brain still learns correlations even without reward), 70% goes into
        eligibility awaiting dopamine gating.
        """
        s = spikes.to(self.device)

        # Decay the eligibility trace every step regardless.
        self.eligibility *= self._elig_decay

        if s.sum() == 0:
            self.update_traces(s)
            return

        lr = self.cfg.stdp_lr * lr_gain

        # Standard STDP: pre-before-post -> LTP, post-before-pre -> LTD.
        ltp = self.cfg.stdp_a_plus * torch.outer(s, self.pre_trace)
        ltd = self.cfg.stdp_a_minus * torch.outer(self.post_trace, s)
        dw = lr * (ltp - ltd)
        dw = dw * self.mask.float()

        # Split: immediate unsupervised component + dopamine-gated eligible component.
        self.w = (self.w + 0.3 * dw).clamp(self.cfg.weight_min, self.cfg.weight_max)
        self.w = self.w * self.mask.float()
        self.eligibility = (self.eligibility + 0.7 * dw).clamp(-0.1, 0.1)

        self.update_traces(s)

        used = torch.outer(s, self.pre_trace > 0.01).float() * self.mask.float()
        self.last_used = torch.maximum(self.last_used * 0.999, used)
        self.age += 1

    @torch.no_grad()
    def dopamine(self, signal: float) -> None:
        """Apply the dopamine-gated component of three-factor learning.

        ``signal`` is a scalar in roughly [-1, 1]: positive (reward / reduced prediction
        error) consolidates the eligible changes; negative (punishment / increased error)
        reverses them; zero lets them decay away. This is called once per cycle from the
        main loop with the prediction-error delta as the dopamine signal.

        Neuroscience basis: phasic dopamine release in the VTA/SNc gates synaptic
        consolidation throughout cortex. Positive dopamine (unexpected reward) stamps in
        recent activity patterns; negative (worse than expected) weakens them. The
        eligibility trace carries the *what* (which synapses were active); dopamine carries
        the *whether* (was it good?).
        """
        if abs(signal) < 1e-6:
            return
        consolidate = self.eligibility * signal
        self.w = (self.w + consolidate).clamp(self.cfg.weight_min, self.cfg.weight_max)
        self.w = self.w * self.mask.float()
        # Consumed: zero out the consolidated portion.
        self.eligibility *= (1.0 - min(1.0, abs(signal)))

    @torch.no_grad()
    def hebbian(self, spikes: torch.Tensor, lr_gain: float = 1.0) -> None:
        """Secondary Hebbian rule: strengthen co-active synapses a little."""
        s = spikes.to(self.device)
        if s.sum() == 0:
            return
        corr = torch.outer(s, s) * self.mask.float()
        self.w = (self.w + self.cfg.hebbian_lr * lr_gain * corr).clamp(
            self.cfg.weight_min, self.cfg.weight_max
        )

    @torch.no_grad()
    def homeostasis(self, firing_rate: torch.Tensor) -> None:
        """Synaptic scaling: nudge incoming weights toward the target firing rate.

        If a post neuron fires too much, shrink its inputs; too little, grow them. This
        multiplicative rescaling preserves relative weights (and thus learned structure)
        while stabilising overall activity -- the key anti-runaway mechanism.
        """
        target = self.cfg.target_firing_rate
        rate = firing_rate.to(self.device).clamp_min(1e-6)
        # Scale factor per post neuron (row), gently applied.
        scale = 1.0 + self.cfg.homeostatic_lr * (target - rate) / target
        scale = scale.clamp(0.9, 1.1).unsqueeze(1)  # column vector -> scales rows
        self.w = (self.w * scale).clamp(self.cfg.weight_min, self.cfg.weight_max)
        self.w = self.w * self.mask.float()

    # ------------------------------------------------------------------
    # Structural plasticity
    # ------------------------------------------------------------------
    @torch.no_grad()
    def prune(self, threshold: Optional[float] = None) -> int:
        """Remove (mask off) synapses whose weight is below ``threshold``.

        Returns the number of synapses pruned. Pruning weak connections is how the brain
        sheds noise and keeps wiring metabolically affordable.
        """
        thr = self.cfg.prune_threshold if threshold is None else threshold
        weak = (self.w < thr) & self.mask
        n_pruned = int(weak.sum())
        if n_pruned:
            self.mask = self.mask & ~weak
            self.w = self.w * self.mask.float()
        return n_pruned

    @torch.no_grad()
    def prune_unused(self) -> int:
        """Prune synapses that have not been used for a long time."""
        unused = (self.last_used < 1e-4) & self.mask
        # Only act once the matrix has aged enough to trust the disuse signal.
        if self.age < self.cfg.unused_synapse_patience:
            return 0
        n = int(unused.sum())
        if n:
            self.mask = self.mask & ~unused
            self.w = self.w * self.mask.float()
        return n

    @torch.no_grad()
    def strengthen_frequent(self, factor: float = 1.05) -> None:
        """Sleep-time: boost frequently used pathways (mild potentiation)."""
        boost = (self.last_used > 0.1).float() * (factor - 1.0)
        self.w = (self.w * (1.0 + boost)).clamp(self.cfg.weight_min, self.cfg.weight_max)
        self.w = self.w * self.mask.float()

    @torch.no_grad()
    def grow(self, count: int) -> None:
        """Add ``count`` new neurons: extend the matrix and wire sparse new synapses."""
        if count <= 0:
            return
        new_n = self.n + count
        self.w = utils.resize_matrix(self.w, new_n, 0.0)
        self.mask = utils.resize_matrix(self.mask.float(), new_n, 0.0).bool()
        self.last_used = utils.resize_matrix(self.last_used, new_n, 0.0)
        self.eligibility = utils.resize_matrix(self.eligibility, new_n, 0.0)
        self.pre_trace = utils.resize_vector(self.pre_trace, new_n, 0.0)
        self.post_trace = utils.resize_vector(self.post_trace, new_n, 0.0)

        # Wire the new neurons sparsely to a random subset of existing neurons.
        g = torch.Generator(device="cpu").manual_seed(self.cfg.seed + new_n)
        for idx in range(self.n, new_n):
            k = max(1, int(self.cfg.connection_sparsity * self.n))
            targets = torch.randperm(self.n, generator=g)[:k]
            self.mask[idx, targets] = True   # incoming
            self.mask[targets, idx] = True   # outgoing
            init = torch.rand(k, generator=g).to(self.device) * 0.3
            self.w[idx, targets] = init
            self.w[targets, idx] = init
        self.mask.fill_diagonal_(False)
        self.w = self.w * self.mask.float()
        self.n = new_n

    @torch.no_grad()
    def keep(self, keep_idx: torch.Tensor) -> None:
        """Retain only the given neuron indices (rows & columns)."""
        self.w = utils.select_indices_matrix(self.w, keep_idx)
        self.mask = utils.select_indices_matrix(self.mask.float(), keep_idx).bool()
        self.last_used = utils.select_indices_matrix(self.last_used, keep_idx)
        self.eligibility = utils.select_indices_matrix(self.eligibility, keep_idx)
        self.pre_trace = utils.select_indices(self.pre_trace, keep_idx)
        self.post_trace = utils.select_indices(self.post_trace, keep_idx)
        self.n = int(keep_idx.numel())

    # ------------------------------------------------------------------
    # Diagnostics & serialisation
    # ------------------------------------------------------------------
    @property
    def n_connections(self) -> int:
        return int(self.mask.sum())

    def state_dict(self) -> dict:
        return {
            "n": self.n,
            "w": self.w.cpu(),
            "mask": self.mask.cpu(),
            "last_used": self.last_used.cpu(),
            "eligibility": self.eligibility.cpu(),
            "pre_trace": self.pre_trace.cpu(),
            "post_trace": self.post_trace.cpu(),
            "age": self.age,
        }

    def load_state_dict(self, sd: dict) -> None:
        self.n = sd["n"]
        self.w = sd["w"].to(self.device)
        self.mask = sd["mask"].to(self.device)
        self.last_used = sd["last_used"].to(self.device)
        self.eligibility = sd.get("eligibility", torch.zeros_like(self.w)).to(self.device)
        self.pre_trace = sd["pre_trace"].to(self.device)
        self.post_trace = sd["post_trace"].to(self.device)
        self.age = sd["age"]
