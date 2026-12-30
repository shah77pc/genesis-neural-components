"""Brain rhythms: gamma, theta and alpha oscillations with cross-frequency coupling.

Cortical computation is paced by oscillations. GENESIS implements three canonical bands:

  * **Gamma (30-100 Hz)** -- fast, local. Binds together neurons representing parts of
    the same percept (the "binding by synchrony" hypothesis) and gates plasticity into
    short windows.
  * **Theta (4-8 Hz)** -- slow, hippocampal. Organises memory encoding; spikes that land
    on the rising theta phase are preferentially stored.
  * **Alpha (8-12 Hz)** -- idling / inhibitory. When the brain is not actively processing,
    alpha rises and suppresses activity.

**Cross-frequency coupling**: gamma amplitude is modulated by theta phase (theta-gamma
coupling), the most robustly observed CFC in the brain. We implement it directly: the
gamma drive is multiplied by a factor that waxes and wanes with the theta cycle, so bursts
of gamma ride on each theta peak -- the substrate for ordering items in working memory.

Each oscillator is a simple phase accumulator advanced per timestep. The module exposes a
combined modulatory gain (added to neuron input current) and a *synchrony* readout used by
the metacognitive monitor as a confidence proxy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .config import Config


@dataclass
class OscState:
    gamma: float
    theta: float
    alpha: float
    combined_gain: float
    theta_gamma_coupling: float


class Oscillations:
    """Phase oscillators for gamma / theta / alpha with theta-gamma coupling."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.t = 0
        self.gamma_phase = 0.0
        self.theta_phase = 0.0
        self.alpha_phase = 0.0
        # radians advanced per timestep = 2*pi*freq / steps_per_second
        sps = cfg.timesteps_per_second
        self.gamma_dp = 2 * math.pi * cfg.gamma_freq / sps
        self.theta_dp = 2 * math.pi * cfg.theta_freq / sps
        self.alpha_dp = 2 * math.pi * cfg.alpha_freq / sps
        # Track recent population synchrony for a confidence signal.
        self._sync_ema = 0.0

    def step(self, arousal: float = 0.5) -> OscState:
        """Advance all oscillators one timestep.

        ``arousal`` (0..1, from curiosity) shifts the balance: high arousal boosts gamma
        (active processing) and suppresses alpha (less idling).
        """
        self.t += 1
        self.gamma_phase = (self.gamma_phase + self.gamma_dp) % (2 * math.pi)
        self.theta_phase = (self.theta_phase + self.theta_dp) % (2 * math.pi)
        self.alpha_phase = (self.alpha_phase + self.alpha_dp) % (2 * math.pi)

        gamma = math.sin(self.gamma_phase)
        theta = math.sin(self.theta_phase)
        alpha = math.sin(self.alpha_phase)

        # Theta-gamma cross-frequency coupling: gamma amplitude follows theta phase.
        # (1+cos(theta))/2 is 1 at the theta peak and 0 at the trough.
        coupling = (1.0 + math.cos(self.theta_phase)) / 2.0
        gamma_coupled = gamma * coupling

        # Combined modulatory drive injected into neurons. Arousal tips the balance.
        g = self.cfg.oscillation_gain
        combined = g * (
            (0.5 + arousal) * gamma_coupled
            + 0.5 * theta
            - (1.0 - arousal) * 0.5 * abs(alpha)  # alpha is inhibitory when idle
        )
        return OscState(
            gamma=gamma,
            theta=theta,
            alpha=alpha,
            combined_gain=combined,
            theta_gamma_coupling=coupling,
        )

    @torch.no_grad()
    def synchrony(self, spikes: torch.Tensor) -> float:
        """Estimate population spike synchrony in [0, 1].

        A burst of many neurons firing together is "synchronous"; sparse scattered firing
        is not. We use the fraction firing this step relative to a soft expectation, then
        smooth it. Metacognition reads this as a confidence proxy: confident, coherent
        representations fire in tight synchronous assemblies.
        """
        frac = float((spikes > 0).float().mean())
        # Synchrony is high when a coherent *assembly* is active: neither silent (no
        # representation) nor saturated (everything on -> no information). We model this as
        # a smooth bump that peaks across a broad mid-range of co-activation and falls off
        # only at the extremes. Using a wide tolerance (not the tiny target firing rate)
        # avoids the degenerate case where any normal firing level reads as zero synchrony.
        peak = 0.15          # co-activation level of an ideal active assembly
        width = 0.20         # broad tolerance so realistic firing rates score well
        inst = float(torch.exp(torch.tensor(-((frac - peak) ** 2) / (2 * width ** 2))))
        if frac < 1e-4:      # a silent network is not "confident", it's just off
            inst = 0.0
        self._sync_ema = 0.95 * self._sync_ema + 0.05 * inst
        return self._sync_ema

    def state_dict(self) -> dict:
        return {
            "t": self.t,
            "gamma_phase": self.gamma_phase,
            "theta_phase": self.theta_phase,
            "alpha_phase": self.alpha_phase,
            "sync_ema": self._sync_ema,
        }

    def load_state_dict(self, sd: dict) -> None:
        self.t = sd["t"]
        self.gamma_phase = sd["gamma_phase"]
        self.theta_phase = sd["theta_phase"]
        self.alpha_phase = sd["alpha_phase"]
        self._sync_ema = sd["sync_ema"]
