"""Central configuration for GENESIS.

Every hyperparameter lives here so there are no magic numbers scattered across the
codebase. The defaults match the GENESIS specification exactly. ``Config`` is a plain
dataclass; create one with ``Config()`` for the spec defaults or override any field,
e.g. ``Config(initial_neurons=500, sleep_interval=200)``.

Neuroscience note: biological brains have an enormous number of free "parameters"
(channel densities, time constants, connection probabilities). Here we expose the
handful that matter for the GENESIS dynamics and give each a biologically motivated
default.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Tuple


@dataclass
class Config:
    # ----- Network size -------------------------------------------------------
    initial_neurons: int = 1000          # minimum starting neuron count
    initial_columns: int = 20            # number of cortical columns at birth
    neurons_per_column: int = 50         # 50-100 neurons per column (spec)
    connection_sparsity: float = 0.1     # fraction of possible synapses that exist

    # ----- LIF neuron dynamics ------------------------------------------------
    lif_threshold: float = 1.0           # membrane firing threshold
    lif_decay: float = 0.9               # membrane leak per timestep (mean)
    refractory_period: int = 5           # timesteps a neuron is silent after a spike
    # Heterogeneous membrane time constants: each neuron's decay is drawn from
    # [lif_decay - tau_spread, lif_decay + tau_spread] (clamped to (0,1)).
    tau_spread: float = 0.05
    v_reset: float = 0.0                 # membrane potential after a spike
    lateral_inhibition: float = 0.5      # strength of within/near-column inhibition

    # ----- Synaptic plasticity ------------------------------------------------
    stdp_lr: float = 0.01                # STDP learning rate
    stdp_tau_pre: float = 20.0           # pre-synaptic trace decay (timesteps)
    stdp_tau_post: float = 20.0          # post-synaptic trace decay (timesteps)
    stdp_a_plus: float = 1.0             # LTP scale (pre-before-post -> strengthen)
    stdp_a_minus: float = 1.05           # LTD scale (post-before-pre -> weaken)
    hebbian_lr: float = 0.001            # secondary Hebbian learning rate
    homeostatic_lr: float = 0.001        # synaptic scaling rate
    target_firing_rate: float = 0.05     # desired fraction of neurons active / step
    weight_min: float = 0.0              # weights bounded in [0, 1]
    weight_max: float = 1.0

    # ----- Oscillations (Hz) --------------------------------------------------
    gamma_freq: float = 40.0             # 30-100 Hz, local binding
    theta_freq: float = 6.0              # 4-8 Hz, memory encoding
    alpha_freq: float = 10.0             # 8-12 Hz, idle / inhibition
    oscillation_gain: float = 0.2        # how strongly rhythms modulate current

    # ----- Time -------------------------------------------------------------
    timesteps_per_second: int = 100      # maps simulation steps to "seconds"
    dt: float = 1.0                      # one discrete step

    # ----- Memory ------------------------------------------------------------
    working_memory_capacity: int = 7     # 7 +/- 2 active patterns
    working_memory_slots: int = 9        # hard cap (7 + 2)
    working_memory_decay_seconds: float = 30.0   # decays within 30s sim time
    episodic_capacity: int = 2000        # max stored episodic snapshots
    semantic_capacity: int = 256         # max semantic attractors
    consolidation_repeat_threshold: int = 3      # repeats before episodic->semantic

    # ----- Curiosity ---------------------------------------------------------
    curiosity_decay: float = 0.99        # curiosity signal decay per cycle
    curiosity_low_threshold: float = 0.1 # below this -> explore new input
    curiosity_high_threshold: float = 0.6  # above this -> boost attention/learning
    novelty_match_threshold: float = 0.85  # similarity above which a pattern is "seen"

    # ----- Sleep / consolidation ---------------------------------------------
    sleep_interval: int = 1000           # trigger sleep every N cycles
    sleep_replay_count: int = 64         # episodic replays per sleep
    sleep_min_duration: int = 20         # minimum sleep timesteps
    sleep_duration_per_experience: float = 0.5  # scales with new experiences

    # ----- Growth / pruning --------------------------------------------------
    prune_threshold: float = 0.05        # synapses below this weight are pruned
    growth_threshold: float = 0.9        # column utilisation that triggers growth
    growth_patience: int = 50            # sustained-overload cycles before growth
    unused_synapse_patience: int = 500   # cycles of disuse before a synapse is pruned
    max_neurons: int = 4000              # safety cap for laptop CPUs
    neurogenesis_batch: int = 50         # neurons added per new column

    # ----- Runtime -----------------------------------------------------------
    device: str = "cpu"                  # CPU-first; "cuda" works if available
    seed: int = 42
    log_path: str = "genesis_metrics.log"
    metrics_interval: int = 25           # cycles between metric snapshots

    def __post_init__(self) -> None:
        # Derived quantities, computed once.
        self.working_memory_decay_steps: int = int(
            self.working_memory_decay_seconds * self.timesteps_per_second
        )

    @property
    def column_size_range(self) -> Tuple[int, int]:
        return (50, 100)

    def to_dict(self) -> dict:
        return asdict(self)


# A module-level default instance for convenience / quick scripts.
DEFAULT = Config()
