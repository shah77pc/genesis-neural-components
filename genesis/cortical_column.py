"""Cortical columns and the cortical sheet (Layer 3 -- main processing).

The neocortex is built from repeating *columns*: vertical groups of ~50-100 neurons that
act as a unit. GENESIS mirrors this. Each ``CorticalColumn`` is a contiguous slice of the
global neuron population. Within a column neurons are recurrently connected and compete via
lateral inhibition, so a column tends to settle into one of a few stable activity patterns
-- it *specialises*. Between columns there is also (weaker) lateral inhibition, so different
columns come to represent different features (a soft self-organising map).

Each column carries a tiny **local predictive model**: a linear-ish predictor of its own
next activation vector. The mismatch between that prediction and what actually happens is
the column's local prediction error, which feeds the curiosity engine and modulates
learning. (The heavy hierarchical prediction lives in ``world_model.py``; the column-level
predictor is the cheap, always-on first line.)

The ``CorticalSheet`` owns the *master* ``LIFPopulation`` and ``SynapticMatrix`` for the
whole recurrent network and is the single place where the network is resized -- every
neurogenesis / pruning operation goes through ``grow_column`` / ``remove_neurons`` so the
neuron tensors, the weight matrix and the column bookkeeping always stay consistent.
"""

from __future__ import annotations

from typing import List, Optional

import torch

from .config import Config
from .neuron import LIFPopulation
from .synapse import SynapticMatrix
from . import utils


class CorticalColumn:
    """One cortical column: a named slice ``[start, start+size)`` of the population."""

    def __init__(self, col_id: int, start: int, size: int, level: int, cfg: Config):
        self.id = col_id
        self.start = start
        self.size = size
        self.level = level            # hierarchy level (1 = low / sensory, 2 = higher)
        self.cfg = cfg
        # Local predictive model: predicted next activation of this column.
        self.prediction = torch.zeros(size, device=cfg.device)
        self.last_activation = torch.zeros(size, device=cfg.device)
        self.utilisation = 0.0        # EMA of how saturated the column is
        self.overload_streak = 0      # consecutive overloaded cycles (-> growth)
        self.specialisation = torch.zeros(size, device=cfg.device)  # learned prototype

    @property
    def slice(self) -> slice:
        return slice(self.start, self.start + self.size)

    @torch.no_grad()
    def observe(self, activation: torch.Tensor) -> float:
        """Record this column's activation, update its prediction & return local error.

        Local prediction error = how much the column surprised its own simple model. The
        predictor is an exponential predictor (predict = recent average), which is the
        cheapest sensible "what comes next" model and works well for spike rates.
        """
        act = activation[self.slice].to(self.cfg.device)
        error = float((act - self.prediction).abs().mean())
        # Update the running prediction toward what actually happened.
        self.prediction = 0.7 * self.prediction + 0.3 * act
        # Update specialisation prototype (slow) and utilisation (fraction active).
        self.specialisation = 0.99 * self.specialisation + 0.01 * act
        frac = float((act > 0).float().mean())
        self.utilisation = 0.95 * self.utilisation + 0.05 * frac
        if frac > self.cfg.growth_threshold:
            self.overload_streak += 1
        else:
            self.overload_streak = max(0, self.overload_streak - 1)
        self.last_activation = act
        return error

    def is_overloaded(self) -> bool:
        return self.overload_streak >= self.cfg.growth_patience


class CorticalSheet:
    """Owns the master recurrent network and the set of cortical columns."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.device = cfg.device

        n = cfg.initial_neurons
        self.neurons = LIFPopulation(n, cfg)
        self.synapses = SynapticMatrix(n, cfg)

        # Carve the initial neurons into columns, alternating hierarchy levels so some
        # columns sit "above" others (L1 feeds L2).
        self.columns: List[CorticalColumn] = []
        per = cfg.neurons_per_column
        start = 0
        col_id = 0
        while start + per <= n and col_id < cfg.initial_columns:
            level = 1 if (col_id % 2 == 0) else 2
            self.columns.append(CorticalColumn(col_id, start, per, level, cfg))
            start += per
            col_id += 1
        # Any leftover neurons join a final catch-all column.
        if start < n:
            self.columns.append(
                CorticalColumn(col_id, start, n - start, 1, cfg)
            )

        # Precompute a lateral-inhibition template (block structure: strong within a
        # column, weak between). Rebuilt whenever the network is resized.
        self._build_inhibition()

    # ------------------------------------------------------------------
    @torch.no_grad()
    def _build_inhibition(self) -> None:
        """Build per-column inhibition helpers.

        ``col_of`` maps each neuron to its column id. ``_col_onehot`` is a
        ``[n_columns, n_neurons]`` membership matrix and ``_col_sizes`` the neuron count per
        column -- precomputed so ``lateral_inhibition`` can compute every column's mean
        activity with two matrix ops instead of a per-column Python loop (identical values,
        no loop). Rebuilt whenever the network is resized.
        """
        n = self.neurons.n
        self.col_of = torch.full((n,), -1, dtype=torch.long, device=self.device)
        for c in self.columns:
            self.col_of[c.slice] = c.id
        m = len(self.columns)
        onehot = torch.zeros((m, n), device=self.device)
        sizes = torch.zeros(m, device=self.device)
        for i, c in enumerate(self.columns):
            onehot[i, c.slice] = 1.0
            sizes[i] = float(c.size)
        self._col_onehot = onehot               # [m, n]
        self._col_sizes = sizes.clamp_min(1.0)  # [m]

    @torch.no_grad()
    def lateral_inhibition(self, spikes: torch.Tensor) -> torch.Tensor:
        """Compute per-neuron lateral inhibition current.

        Each neuron is inhibited in proportion to how active its column-mates are
        (strong, within-column competition) plus a weaker global term (between-column).
        This implements soft winner-take-all so columns sharpen into distinct codes.
        """
        n = self.neurons.n
        if not self.columns:
            return torch.zeros(n, device=self.device)
        s = spikes.to(self.device)
        global_drive = float(s.mean()) * self.cfg.lateral_inhibition * 0.25
        # Per-column mean activity via one matmul: (onehot @ spikes) / sizes  -> [m]
        col_mean = (self._col_onehot @ s) / self._col_sizes
        col_inh = col_mean * self.cfg.lateral_inhibition + global_drive       # [m]
        # Scatter each column's inhibition back onto its neurons via the membership matrix.
        inh = col_inh @ self._col_onehot                                      # [n]
        return inh

    @torch.no_grad()
    def step(self, external_current: torch.Tensor, osc_gain: float = 0.0) -> torch.Tensor:
        """Advance the whole cortical network one timestep.

        ``external_current`` is the bottom-up drive from the thalamus (already gated).
        Recurrent synaptic current is added, lateral inhibition subtracted, oscillatory
        drive injected, then the LIF population steps and returns spikes.
        """
        n = self.neurons.n
        ext = external_current.to(self.device)
        if ext.numel() != n:
            ext = utils.resize_vector(ext, n, 0.0)

        recurrent = self.synapses.propagate(self.neurons.spikes)
        inhibition = self.lateral_inhibition(self.neurons.spikes)
        spikes = self.neurons.step(ext + recurrent, inhibition=inhibition, osc_gain=osc_gain)
        return spikes

    @torch.no_grad()
    def learn(self, lr_gain: float = 1.0) -> None:
        """Apply STDP + Hebbian plasticity for the current spikes."""
        spikes = self.neurons.spikes
        self.synapses.stdp(spikes, lr_gain=lr_gain)
        self.synapses.hebbian(spikes, lr_gain=lr_gain)

    @torch.no_grad()
    def observe_columns(self, spikes: torch.Tensor) -> float:
        """Let every column update its local predictor; return mean local error."""
        if not self.columns:
            return 0.0
        errs = [c.observe(spikes) for c in self.columns]
        return float(sum(errs) / len(errs))

    # ------------------------------------------------------------------
    # Structural plasticity -- the SINGLE resize path.
    # ------------------------------------------------------------------
    @torch.no_grad()
    def grow_column(self, level: int = 1, size: Optional[int] = None) -> Optional[CorticalColumn]:
        """Add a new cortical column (and its neurons) to the network.

        Returns the new column, or ``None`` if the neuron cap is reached.
        """
        size = size or self.cfg.neurons_per_column
        if self.neurons.n + size > self.cfg.max_neurons:
            return None
        start = self.neurons.n
        self.neurons.grow(size)
        self.synapses.grow(size)
        col = CorticalColumn(len(self.columns), start, size, level, self.cfg)
        self.columns.append(col)
        self._build_inhibition()
        return col

    @torch.no_grad()
    def remove_neurons(self, dead_idx: torch.Tensor) -> int:
        """Remove the given neuron indices everywhere and rebuild columns.

        Used by pruning when neurons become completely disconnected/silent. We keep the
        complement, reindex the master tensors, then rebuild contiguous columns over the
        survivors (column identities are preserved by relative order).
        """
        n = self.neurons.n
        dead = torch.zeros(n, dtype=torch.bool, device=self.device)
        dead[dead_idx] = True
        if int(dead.sum()) == 0:
            return 0
        keep_idx = torch.nonzero(~dead, as_tuple=False).flatten()
        removed = n - int(keep_idx.numel())

        # Recompute how many survivors fall in each column to resize columns.
        survivors_per_col = {}
        for c in self.columns:
            col_mask = (self.col_of[keep_idx] == c.id)
            survivors_per_col[c.id] = int(col_mask.sum())

        self.neurons.keep(keep_idx)
        self.synapses.keep(keep_idx)

        # Rebuild contiguous columns over survivors, dropping emptied columns.
        new_cols: List[CorticalColumn] = []
        start = 0
        for c in self.columns:
            sz = survivors_per_col.get(c.id, 0)
            if sz == 0:
                continue
            nc = CorticalColumn(len(new_cols), start, sz, c.level, self.cfg)
            nc.utilisation = c.utilisation
            new_cols.append(nc)
            start += sz
        self.columns = new_cols
        self._build_inhibition()
        return removed

    @torch.no_grad()
    def dead_neuron_indices(self) -> torch.Tensor:
        """Neurons with no remaining incoming/outgoing synapses and ~zero firing."""
        has_in = self.synapses.mask.any(dim=1)
        has_out = self.synapses.mask.any(dim=0)
        connected = has_in | has_out
        silent = self.neurons.firing_rate < 1e-5
        dead = (~connected) & silent
        return torch.nonzero(dead, as_tuple=False).flatten()

    # ------------------------------------------------------------------
    @property
    def n_neurons(self) -> int:
        return self.neurons.n

    @property
    def n_connections(self) -> int:
        return self.synapses.n_connections

    def column_utilisation(self) -> List[float]:
        return [c.utilisation for c in self.columns]

    def state_dict(self) -> dict:
        return {
            "neurons": self.neurons.state_dict(),
            "synapses": self.synapses.state_dict(),
            "columns": [
                {
                    "id": c.id, "start": c.start, "size": c.size, "level": c.level,
                    "utilisation": c.utilisation,
                    "specialisation": c.specialisation.cpu(),
                    "prediction": c.prediction.cpu(),
                }
                for c in self.columns
            ],
        }

    def load_state_dict(self, sd: dict) -> None:
        self.neurons.load_state_dict(sd["neurons"])
        self.synapses.load_state_dict(sd["synapses"])
        self.columns = []
        for cd in sd["columns"]:
            c = CorticalColumn(cd["id"], cd["start"], cd["size"], cd["level"], self.cfg)
            c.utilisation = cd["utilisation"]
            c.specialisation = cd["specialisation"].to(self.device)
            c.prediction = cd["prediction"].to(self.device)
            self.columns.append(c)
        self._build_inhibition()
