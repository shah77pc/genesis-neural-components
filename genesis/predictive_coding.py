"""Predictive coding layer: local learning that approximates backpropagation.

The deepest gap in GENESIS (and the field) is that STDP is local but weak, while
backpropagation is good but non-local. Predictive coding offers a principled bridge:

    Each cortical level maintains a PREDICTION of the level below.
    Only the PREDICTION ERROR propagates upward.
    Weight updates are LOCAL: each level adjusts its weights to reduce its own error.

Under the right conditions (Rao & Ballard 1999, Whittington & Bogacz 2017), this is
*mathematically equivalent to backpropagation* — but using only local computation. No
global error signal, no weight transport, no storing activations. Each level only talks
to its immediate neighbours.

The hierarchy:
    Level 0 (sensory):   raw input (given, not predicted)
    Level 1 (low cortex): predicts Level 0, sends error upward
    Level 2 (high cortex): predicts Level 1, sends error upward
    ...

Each level has:
    - A representation ``r`` (the current best guess of what's happening at this level)
    - A prediction ``p = W_down @ r`` sent to the level below
    - An error ``e = actual_below - p`` received from below
    - A local update rule: adjust r to reduce e (gradient descent on local error)
    - A weight update: adjust W_down to better predict the level below

No autograd. The "gradients" are computed analytically from the prediction errors — this
is the key insight that makes predictive coding both local AND principled.
"""

from __future__ import annotations

from typing import List, Optional

import torch

from .config import Config
from . import utils


class PCLevel:
    """One level of the predictive coding hierarchy."""

    def __init__(self, size: int, child_size: int, cfg: Config, lr: float = 0.01):
        self.size = size
        self.child_size = child_size
        self.device = cfg.device
        self.lr = lr

        # Representation at this level (the "belief" about what's happening).
        self.r = torch.zeros(size, device=self.device)
        # Top-down prediction weights: r at this level predicts the level below.
        g = torch.Generator(device="cpu").manual_seed(cfg.seed + size + child_size)
        self.W_down = (torch.randn(child_size, size, generator=g) * 0.1).to(self.device)
        # Prediction error from the level below.
        self.error = torch.zeros(child_size, device=self.device)
        # Precision (inverse variance) — how much to trust the error. Learnable per-unit.
        self.precision = torch.ones(child_size, device=self.device) * 1.0

    @torch.no_grad()
    def predict(self) -> torch.Tensor:
        """Generate the top-down prediction of the level below."""
        return self.W_down @ self.r

    @torch.no_grad()
    def compute_error(self, actual_below: torch.Tensor) -> torch.Tensor:
        """Prediction error = what actually happened - what I predicted."""
        pred = self.predict()
        n = min(pred.numel(), actual_below.numel())
        self.error = torch.zeros(self.child_size, device=self.device)
        self.error[:n] = (actual_below[:n] - pred[:n])
        return self.error

    @torch.no_grad()
    def update_representation(self) -> None:
        """Update this level's representation to reduce prediction error.

        This is the "inference" step: adjust r so that W_down @ r better matches what the
        level below actually did. The update direction is W_down^T @ (precision * error) —
        the transpose of the forward prediction, exactly like the backward pass in backprop,
        but computed locally from the error at the level below.
        """
        weighted_error = self.precision * self.error
        # Gradient of r: push r in the direction that reduces the squared error.
        dr = self.W_down.T @ weighted_error
        self.r = self.r + self.lr * dr
        # Keep r bounded and mildly sparse (ReLU-like).
        self.r = self.r.clamp(0.0, 2.0)

    @torch.no_grad()
    def update_weights(self) -> None:
        """Update the prediction weights to reduce the error.

        dW = precision * error @ r^T — a Hebbian-like outer product of the error and the
        representation. This is the *learning* step, and it's fully local: each weight
        updates based only on the error it's responsible for and the representation it
        predicted from.
        """
        weighted_error = self.precision * self.error
        dW = self.lr * 0.1 * torch.outer(weighted_error, self.r)
        self.W_down = self.W_down + dW
        # Gentle weight decay to prevent explosion (no backprop to regularize).
        self.W_down *= 0.999

    @torch.no_grad()
    def update_precision(self) -> None:
        """Slowly adapt precision based on recent error magnitude.

        Levels with consistently low error become high-precision (confident predictions).
        Levels with high error become low-precision (uncertain, exploratory). This is how
        the brain automatically weights reliable vs unreliable predictions.
        """
        err_mag = self.error.abs()
        # Precision rises when errors are small, falls when large.
        target = 1.0 / (err_mag + 0.1)
        self.precision = 0.99 * self.precision + 0.01 * target
        self.precision = self.precision.clamp(0.1, 10.0)


class PredictiveCodingHierarchy:
    """A stack of predictive coding levels that learns by local error minimization.

    Wired into the cortical sheet: level 0 receives the raw sensory input, level 1
    receives cortical column activations, and each level predicts the one below. The
    hierarchy's top-level representation and cumulative error are fed back into the
    brain's curiosity and learning-rate systems.
    """

    def __init__(self, cfg: Config, level_sizes: List[int]):
        """``level_sizes``: [sensory_dim, level1_dim, level2_dim, ...] bottom to top."""
        self.cfg = cfg
        self.device = cfg.device
        self.levels: List[PCLevel] = []
        for i in range(1, len(level_sizes)):
            self.levels.append(
                PCLevel(level_sizes[i], level_sizes[i - 1], cfg, lr=cfg.stdp_lr)
            )

    @torch.no_grad()
    def step(self, sensory_input: torch.Tensor, cortical_activations: Optional[torch.Tensor] = None) -> dict:
        """Run one cycle of predictive coding inference + learning.

        Bottom-up: compute errors from sensory input upward.
        Top-down: update representations downward.
        Local learning: update weights at each level.

        Returns a dict with the total error, top-level representation, and per-level errors.
        """
        # Set the bottom-level input.
        if not self.levels:
            return {"total_error": 0.0, "top_repr": sensory_input, "level_errors": []}

        # Bottom-up pass: compute prediction errors from the bottom up.
        below = sensory_input.to(self.device)
        errors = []
        for level in self.levels:
            err = level.compute_error(below)
            errors.append(float(err.abs().mean()))
            # The error (precision-weighted) propagates up as the "input" to the next level.
            below = (level.precision * err).clamp(-2, 2)

        # If cortical activations available, inject them as a prior on level 1's representation.
        if cortical_activations is not None and len(self.levels) >= 1:
            ca = cortical_activations.to(self.device)
            n = min(ca.numel(), self.levels[0].size)
            self.levels[0].r[:n] = 0.7 * self.levels[0].r[:n] + 0.3 * ca[:n]

        # Top-down pass: update representations to reduce errors (inference).
        for level in reversed(self.levels):
            level.update_representation()

        # Local learning: update weights and precisions at each level.
        for level in self.levels:
            level.update_weights()
            level.update_precision()

        total_error = sum(errors) / max(1, len(errors))
        top_repr = self.levels[-1].r if self.levels else sensory_input

        return {
            "total_error": total_error,
            "top_repr": top_repr,
            "level_errors": errors,
        }

    @torch.no_grad()
    def top_down_prediction(self) -> torch.Tensor:
        """Generate the full top-down prediction chain: what the hierarchy *expects*
        the sensory input to look like, based on its current high-level representation."""
        if not self.levels:
            return torch.zeros(1, device=self.device)
        pred = self.levels[-1].r
        for level in reversed(self.levels):
            pred = level.W_down @ pred
            pred = pred.clamp(0, 2)
        return pred

    def state_dict(self) -> dict:
        return {
            "levels": [
                {
                    "r": lv.r.cpu(), "W_down": lv.W_down.cpu(),
                    "precision": lv.precision.cpu(),
                }
                for lv in self.levels
            ]
        }

    def load_state_dict(self, sd: dict) -> None:
        for lv, d in zip(self.levels, sd.get("levels", [])):
            lv.r = d["r"].to(self.device)
            lv.W_down = d["W_down"].to(self.device)
            lv.precision = d["precision"].to(self.device)
