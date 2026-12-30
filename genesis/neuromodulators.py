"""Idea 3 — Chemical Weather: spatially-varying neuromodulatory fields.

Instead of a single global dopamine scalar, the brain maintains 2D chemical concentration
fields over the neural population. Each field diffuses and decays like a real chemical,
and locally modulates neuron properties (learning rate, threshold, time constant).

Four neuromodulatory systems:

  * **Dopamine** — high near neurons that recently contributed to correct predictions.
    Gates synaptic consolidation (three-factor STDP).
  * **Norepinephrine** — globally tracks overall uncertainty. High = explore mode
    (lower thresholds, broader learning), low = exploit mode.
  * **Serotonin** — slowly tracks cumulative reward / "mood". Low mood = impatience,
    seeking bigger faster rewards.
  * **Acetylcholine** — high in regions processing novel input. Sharpens attention
    locally by boosting gain on those neurons.

Each field is a 1D tensor the same size as the neuron population (conceptually a flattened
spatial map). Fields diffuse to neighbours each step (simulating volume transmission) and
decay toward baseline.
"""

from __future__ import annotations

import torch

from .config import Config
from . import utils


class NeuromodulatoryField:
    """A single chemical field over the neural population."""

    def __init__(self, n: int, baseline: float, decay: float, diffusion: float,
                 device: str = "cpu"):
        self.n = n
        self.baseline = baseline
        self.decay = decay
        self.diffusion = diffusion
        self.device = device
        self.field = torch.full((n,), baseline, device=device)

    @torch.no_grad()
    def inject(self, indices: torch.Tensor, amount: float) -> None:
        """Release chemical at specific neuron locations."""
        if indices.numel() == 0 or abs(amount) < 1e-8:
            return
        idx = indices.to(self.device).long()
        self.field[idx] = (self.field[idx] + amount).clamp(0.0, 2.0)

    @torch.no_grad()
    def inject_global(self, amount: float) -> None:
        """Release chemical uniformly across the whole population."""
        self.field = (self.field + amount).clamp(0.0, 2.0)

    @torch.no_grad()
    def step(self) -> None:
        """Decay toward baseline and diffuse to neighbours."""
        self.field = self.field * self.decay + self.baseline * (1.0 - self.decay)
        if self.diffusion > 0 and self.n > 2:
            left = torch.roll(self.field, 1)
            right = torch.roll(self.field, -1)
            self.field = (1.0 - self.diffusion) * self.field + \
                         self.diffusion * 0.5 * (left + right)
        self.field = self.field.clamp(0.0, 2.0)

    @torch.no_grad()
    def grow(self, count: int) -> None:
        pad = torch.full((count,), self.baseline, device=self.device)
        self.field = torch.cat([self.field, pad])
        self.n += count

    @torch.no_grad()
    def keep(self, keep_idx: torch.Tensor) -> None:
        self.field = utils.select_indices(self.field, keep_idx)
        self.n = int(keep_idx.numel())

    def state_dict(self) -> dict:
        return {"field": self.field.cpu(), "n": self.n}

    def load_state_dict(self, sd: dict) -> None:
        self.field = sd["field"].to(self.device)
        self.n = sd["n"]


class Neuromodulators:
    """The four neuromodulatory fields that create the brain's 'chemical weather'."""

    def __init__(self, cfg: Config, n: int):
        self.cfg = cfg
        self.device = cfg.device
        self.n = n

        # Dopamine: fast-acting reward/prediction signal. Decays quickly.
        self.dopamine = NeuromodulatoryField(
            n, baseline=0.5, decay=0.92, diffusion=0.05, device=self.device)
        # Norepinephrine: tracks overall uncertainty. Medium decay.
        self.norepinephrine = NeuromodulatoryField(
            n, baseline=0.5, decay=0.97, diffusion=0.15, device=self.device)
        # Serotonin: slow "mood" — cumulative reward tracker. Very slow decay.
        self.serotonin = NeuromodulatoryField(
            n, baseline=0.5, decay=0.995, diffusion=0.10, device=self.device)
        # Acetylcholine: attention/novelty sharpener. Fast, local.
        self.acetylcholine = NeuromodulatoryField(
            n, baseline=0.3, decay=0.90, diffusion=0.03, device=self.device)

    @torch.no_grad()
    def update(self, spikes: torch.Tensor, prediction_error: float,
               novelty: float, reward: float) -> None:
        """Update all four fields based on the current brain state."""
        fired = torch.nonzero(spikes > 0, as_tuple=False).flatten()

        # Dopamine: released at neurons that fired when prediction improved.
        da_amount = reward * 0.3
        self.dopamine.inject(fired, da_amount)
        self.dopamine.inject_global(reward * 0.05)

        # Norepinephrine: global uncertainty signal.
        ne_amount = (prediction_error - 0.5) * 0.2
        self.norepinephrine.inject_global(ne_amount)

        # Serotonin: slow cumulative reward tracking.
        self.serotonin.inject_global(reward * 0.02)

        # Acetylcholine: released where novel input activates neurons.
        if novelty > 0.3:
            ach_amount = novelty * 0.2
            self.acetylcholine.inject(fired, ach_amount)

        # All fields diffuse and decay.
        self.dopamine.step()
        self.norepinephrine.step()
        self.serotonin.step()
        self.acetylcholine.step()

    @torch.no_grad()
    def modulate_thresholds(self, base_threshold: torch.Tensor) -> torch.Tensor:
        """Adjust neuron firing thresholds based on local neuromodulator concentrations."""
        n = base_threshold.numel()
        ne = utils.resize_vector(self.norepinephrine.field, n, 0.5)
        # High norepinephrine lowers thresholds (easier to fire = explore).
        mod = 1.0 - 0.15 * (ne - 0.5)
        return (base_threshold * mod).clamp(0.3, 3.0)

    @torch.no_grad()
    def modulate_lr(self, base_lr: float) -> torch.Tensor:
        """Per-neuron learning rate modulation from dopamine and acetylcholine."""
        da = self.dopamine.field
        ach = self.acetylcholine.field
        gain = 0.5 + 0.5 * da + 0.3 * ach
        return (gain * base_lr).clamp(0.0, base_lr * 4.0)

    @torch.no_grad()
    def mood(self) -> float:
        """Global mood (0=depressed, 1=happy) from serotonin level."""
        return float(self.serotonin.field.mean().clamp(0.0, 1.0))

    @torch.no_grad()
    def grow(self, count: int) -> None:
        for f in [self.dopamine, self.norepinephrine, self.serotonin, self.acetylcholine]:
            f.grow(count)
        self.n += count

    @torch.no_grad()
    def keep(self, keep_idx: torch.Tensor) -> None:
        for f in [self.dopamine, self.norepinephrine, self.serotonin, self.acetylcholine]:
            f.keep(keep_idx)
        self.n = int(keep_idx.numel())

    def state_dict(self) -> dict:
        return {
            "dopamine": self.dopamine.state_dict(),
            "norepinephrine": self.norepinephrine.state_dict(),
            "serotonin": self.serotonin.state_dict(),
            "acetylcholine": self.acetylcholine.state_dict(),
        }

    def load_state_dict(self, sd: dict) -> None:
        self.dopamine.load_state_dict(sd["dopamine"])
        self.norepinephrine.load_state_dict(sd["norepinephrine"])
        self.serotonin.load_state_dict(sd["serotonin"])
        self.acetylcholine.load_state_dict(sd["acetylcholine"])
        self.n = self.dopamine.n
