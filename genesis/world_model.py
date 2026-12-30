"""Predictive processing: the hierarchical world model.

The predictive-processing view of the brain says cortex is fundamentally a *prediction
machine*: each level continuously predicts the activity of the level below, and only the
**prediction error** (the part it got wrong) propagates forward. Learning is driven by
minimising that error -- but here, crucially, WITHOUT backpropagation. The error is a
scalar/vector signal that *modulates local STDP*: surprising input raises the learning
rate so the network rewires to better predict it next time.

GENESIS implements a two-level hierarchy:

  * **Low level** predicts the next *sensory* spike vector (pixels/characters/spectra).
  * **High level** predicts the next *compressed concept* (the column-level activation).

Predictions are made with simple, biologically plausible predictors -- an exponential
forecast of the recent state -- not learned weight matrices trained by gradient descent.
Top-down predictions from the high level are subtracted from bottom-up signals to form the
error; the magnitude of that error is the curiosity/learning drive returned each cycle.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch

from .config import Config
from . import utils


@dataclass
class PredictionResult:
    error: float                 # scalar prediction error in [0, ~1]
    low_error: float
    high_error: float
    error_vector: torch.Tensor   # per-unit low-level error (drives targeted learning)


class WorldModel:
    """Two-level predictive coder producing the prediction-error learning signal."""

    def __init__(self, cfg: Config, n_sensory: int, n_concept: int):
        self.cfg = cfg
        self.device = cfg.device
        self.n_sensory = n_sensory
        self.n_concept = n_concept

        # Predicted next states at each level (exponential predictors).
        self.low_pred = torch.zeros(n_sensory, device=self.device)
        self.high_pred = torch.zeros(n_concept, device=self.device)
        # Top-down expectation that biases the low level (high -> low message passing).
        self.topdown = torch.zeros(n_sensory, device=self.device)

    @torch.no_grad()
    def predict_and_compare(
        self,
        sensory: torch.Tensor,
        concept: torch.Tensor,
    ) -> PredictionResult:
        """Compare current input to the prediction, then update predictions.

        ``sensory`` : the actual (gated) sensory spike vector this cycle.
        ``concept`` : the actual high-level cortical activation this cycle.
        Returns the prediction error that drives curiosity and STDP modulation.
        """
        s = utils.resize_vector(sensory.to(self.device).float(), self.n_sensory, 0.0)
        c = utils.resize_vector(concept.to(self.device).float(), self.n_concept, 0.0)

        # Bottom-up vs (prediction + top-down expectation) at the low level.
        expected_low = (self.low_pred + 0.5 * self.topdown).clamp(0, 1)
        low_err_vec = (s - expected_low).abs()
        low_error = float(low_err_vec.mean())

        # High level error.
        high_err_vec = (c - self.high_pred).abs()
        high_error = float(high_err_vec.mean())

        # Update the predictors toward what actually happened (online forecasting).
        self.low_pred = 0.7 * self.low_pred + 0.3 * s
        self.high_pred = 0.7 * self.high_pred + 0.3 * c
        # Top-down message: the high level's expectation projected onto sensory space
        # (cheap fixed projection -- a broadcast of concept energy).
        self.topdown = 0.9 * self.topdown + 0.1 * float(c.mean())

        # Combine levels: low-level surprise dominates, high-level adds context.
        error = 0.7 * low_error + 0.3 * high_error
        return PredictionResult(
            error=error,
            low_error=low_error,
            high_error=high_error,
            error_vector=low_err_vec,
        )

    @torch.no_grad()
    def grow(self, n_sensory: Optional[int] = None, n_concept: Optional[int] = None) -> None:
        if n_sensory and n_sensory != self.n_sensory:
            self.low_pred = utils.resize_vector(self.low_pred, n_sensory, 0.0)
            self.topdown = utils.resize_vector(self.topdown, n_sensory, 0.0)
            self.n_sensory = n_sensory
        if n_concept and n_concept != self.n_concept:
            self.high_pred = utils.resize_vector(self.high_pred, n_concept, 0.0)
            self.n_concept = n_concept

    def state_dict(self) -> dict:
        return {
            "low_pred": self.low_pred.cpu(),
            "high_pred": self.high_pred.cpu(),
            "topdown": self.topdown.cpu(),
            "n_sensory": self.n_sensory,
            "n_concept": self.n_concept,
        }

    def load_state_dict(self, sd: dict) -> None:
        self.low_pred = sd["low_pred"].to(self.device)
        self.high_pred = sd["high_pred"].to(self.device)
        self.topdown = sd["topdown"].to(self.device)
        self.n_sensory = sd["n_sensory"]
        self.n_concept = sd["n_concept"]
