"""Leaky Integrate-and-Fire (LIF) neuron population.

The LIF neuron is the workhorse of computational neuroscience. Each neuron maintains a
membrane potential ``V`` that:

  * leaks toward rest every timestep (``V <- decay * V``) -- this models the constant
    leakage of ions through the membrane that pulls the cell back to its resting
    potential;
  * integrates incoming synaptic current (``V <- V + I``);
  * fires a spike when ``V`` crosses ``threshold``, then resets and enters a brief
    *refractory period* during which it cannot fire again (this models the
    inactivation of voltage-gated Na+ channels right after an action potential).

Two biologically important touches from the GENESIS spec:

  * **Heterogeneous membrane time constants.** Real neurons are not identical; their
    membrane time constants vary widely. We draw each neuron's ``decay`` from a small
    spread around the configured mean. Heterogeneity de-synchronises the population and
    massively enriches the dynamics.
  * **Lateral inhibition.** Nearby neurons (e.g. within a cortical column) inhibit each
    other, implementing a soft winner-take-all competition. The network supplies an
    inhibition matrix; the population applies it as negative current.

The whole population is vectorised as flat tensors so 1000+ neurons step in a single
op on a laptop CPU. No autograd is ever involved -- everything runs under
``torch.no_grad()``.
"""

from __future__ import annotations

from typing import Optional

import torch

from .config import Config
from . import utils


class LIFPopulation:
    """A vectorised population of LIF neurons with dynamic size."""

    def __init__(self, n: int, cfg: Config):
        self.cfg = cfg
        self.device = cfg.device
        self.n = n
        g = torch.Generator(device="cpu").manual_seed(cfg.seed)

        # Membrane potential, refractory countdown, last-spike record.
        self.v = torch.zeros(n, device=self.device)
        self.refrac = torch.zeros(n, dtype=torch.int32, device=self.device)
        self.spikes = torch.zeros(n, device=self.device)

        # Heterogeneous per-neuron decay (membrane time constant) and threshold.
        spread = cfg.tau_spread
        decay = cfg.lif_decay + (torch.rand(n, generator=g) * 2 - 1) * spread
        self.decay = decay.clamp(0.05, 0.999).to(self.device)
        self.threshold = torch.full((n,), cfg.lif_threshold, device=self.device)

        # Running estimate of each neuron's firing rate (for homeostasis & metrics).
        self.firing_rate = torch.zeros(n, device=self.device)

    # ------------------------------------------------------------------
    # Core dynamics
    # ------------------------------------------------------------------
    @torch.no_grad()
    def step(
        self,
        input_current: torch.Tensor,
        inhibition: Optional[torch.Tensor] = None,
        osc_gain: float = 0.0,
    ) -> torch.Tensor:
        """Advance the population one timestep and return the binary spike vector.

        ``input_current``  : per-neuron synaptic + sensory drive this step.
        ``inhibition``     : optional per-neuron negative current (lateral inhibition).
        ``osc_gain``       : additive oscillatory drive shared across the population
                             (brain rhythms gently push the whole pool up/down).
        """
        I = input_current.to(self.device)
        if inhibition is not None:
            I = I - inhibition.to(self.device)
        if osc_gain:
            I = I + osc_gain

        # Neurons in their refractory period do not integrate input.
        active = (self.refrac <= 0).float()

        # Leak + integrate.
        self.v = self.decay * self.v + active * I
        # Membrane potential cannot go arbitrarily negative.
        self.v = self.v.clamp_min(-2.0)

        # Fire where threshold is crossed and the neuron is not refractory.
        fired = (self.v >= self.threshold) & (self.refrac <= 0)
        self.spikes = fired.float()

        # Reset fired neurons and arm their refractory countdown.
        self.v = torch.where(fired, torch.full_like(self.v, self.cfg.v_reset), self.v)
        self.refrac = torch.where(
            fired,
            torch.full_like(self.refrac, self.cfg.refractory_period),
            (self.refrac - 1).clamp_min(0),
        )

        # Slow EMA of firing rate.
        self.firing_rate = 0.99 * self.firing_rate + 0.01 * self.spikes
        return self.spikes

    @torch.no_grad()
    def reset_state(self) -> None:
        """Clear dynamic state (membrane, refractory) but keep learned parameters."""
        self.v.zero_()
        self.refrac.zero_()
        self.spikes.zero_()

    # ------------------------------------------------------------------
    # Dynamic resizing (neurogenesis / pruning)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def grow(self, count: int) -> None:
        """Add ``count`` fresh neurons with heterogeneous parameters."""
        if count <= 0:
            return
        g = torch.Generator(device="cpu").manual_seed(self.cfg.seed + self.n)
        new_decay = (
            self.cfg.lif_decay + (torch.rand(count, generator=g) * 2 - 1) * self.cfg.tau_spread
        ).clamp(0.05, 0.999).to(self.device)

        self.v = utils.resize_vector(self.v, self.n + count, 0.0)
        self.refrac = utils.resize_vector(self.refrac, self.n + count, 0).to(torch.int32)
        self.spikes = utils.resize_vector(self.spikes, self.n + count, 0.0)
        self.firing_rate = utils.resize_vector(self.firing_rate, self.n + count, 0.0)
        self.threshold = utils.resize_vector(
            self.threshold, self.n + count, self.cfg.lif_threshold
        )
        self.decay = torch.cat([self.decay, new_decay], dim=0)
        self.n += count

    @torch.no_grad()
    def keep(self, keep_idx: torch.Tensor) -> None:
        """Retain only the neurons at ``keep_idx`` (used when removing dead neurons)."""
        self.v = utils.select_indices(self.v, keep_idx)
        self.refrac = utils.select_indices(self.refrac, keep_idx)
        self.spikes = utils.select_indices(self.spikes, keep_idx)
        self.firing_rate = utils.select_indices(self.firing_rate, keep_idx)
        self.threshold = utils.select_indices(self.threshold, keep_idx)
        self.decay = utils.select_indices(self.decay, keep_idx)
        self.n = int(keep_idx.numel())

    # ------------------------------------------------------------------
    # Serialisation helpers (pickle the whole brain).
    # ------------------------------------------------------------------
    def state_dict(self) -> dict:
        return {
            "n": self.n,
            "v": self.v.cpu(),
            "refrac": self.refrac.cpu(),
            "spikes": self.spikes.cpu(),
            "decay": self.decay.cpu(),
            "threshold": self.threshold.cpu(),
            "firing_rate": self.firing_rate.cpu(),
        }

    def load_state_dict(self, sd: dict) -> None:
        self.n = sd["n"]
        self.v = sd["v"].to(self.device)
        self.refrac = sd["refrac"].to(self.device)
        self.spikes = sd["spikes"].to(self.device)
        self.decay = sd["decay"].to(self.device)
        self.threshold = sd["threshold"].to(self.device)
        self.firing_rate = sd["firing_rate"].to(self.device)
