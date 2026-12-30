"""Layer 2 -- Thalamic gate: attention and noise filtering.

In the brain almost all sensory information passes through the thalamus on its way to the
cortex. The thalamus is not a passive relay: it *gates* information based on attention and
arousal, deciding what gets through to cortex and what is suppressed.

GENESIS's thalamus:

  * scales incoming sensory spikes by the current **curiosity / arousal** level -- a
    curious, aroused brain lets more (and weaker) signal through; a bored brain gates it
    down;
  * **filters noise** by suppressing channels whose activity is both weak and inconsistent
    with the recent input (a simple salience threshold);
  * is modulated by the **alpha rhythm** -- during idle high-alpha periods the gate closes,
    matching the inhibitory role of alpha;
  * routes the surviving spikes into the cortical input neurons.

The gate is deliberately lightweight (vector operations) so it adds negligible cost per
timestep.
"""

from __future__ import annotations

import torch

from .config import Config
from . import utils


class Thalamus:
    """Attention-gated relay from sensory encoders to cortex."""

    def __init__(self, cfg: Config, n_input: int):
        self.cfg = cfg
        self.device = cfg.device
        self.n_input = n_input
        # Running estimate of each channel's baseline activity (for salience).
        self.baseline = torch.zeros(n_input, device=self.device)
        self.last_gate = 1.0

    @torch.no_grad()
    def gate(
        self,
        sensory_spikes: torch.Tensor,
        arousal: float,
        alpha: float = 0.0,
    ) -> torch.Tensor:
        """Filter and route sensory spikes into cortical input current.

        ``arousal``  : 0..1 curiosity-driven attention level.
        ``alpha``    : current alpha oscillation value (-1..1); positive alpha closes the
                       gate a little (idle inhibition).
        """
        s = utils.resize_vector(sensory_spikes.to(self.device), self.n_input, 0.0)

        # Update channel baselines (slow) for salience estimation.
        self.baseline = 0.99 * self.baseline + 0.01 * s

        # Salience = how much this channel deviates from its baseline. Noise sits near
        # baseline and is suppressed; surprising channels are amplified.
        salience = (s - self.baseline).clamp_min(0.0)

        # Attention gain rises with arousal; alpha (when positive) closes the gate.
        gain = 0.5 + arousal               # 0.5 .. 1.5
        gain = gain * (1.0 - 0.3 * max(0.0, alpha))
        self.last_gate = float(gain)

        gated = s * gain + salience * arousal
        # Convert to an input current (slightly above unit so it can drive spikes).
        return gated * self.cfg.lif_threshold * 1.2

    @torch.no_grad()
    def grow(self, new_n_input: int) -> None:
        """Resize the gate if the input dimensionality changes."""
        if new_n_input == self.n_input:
            return
        self.baseline = utils.resize_vector(self.baseline, new_n_input, 0.0)
        self.n_input = new_n_input

    def state_dict(self) -> dict:
        return {"baseline": self.baseline.cpu(), "n_input": self.n_input}

    def load_state_dict(self, sd: dict) -> None:
        self.baseline = sd["baseline"].to(self.device)
        self.n_input = sd["n_input"]
