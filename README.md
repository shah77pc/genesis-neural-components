# GENESIS: spiking-network research components

I built GENESIS to explore local learning and stateful neural computations using lightweight PyTorch simulations. This release is a selected, source-only set of the original numerical modules rather than the complete research workspace.

The components include vectorized leaky integrate-and-fire (LIF) neurons, masked recurrent synapses with trace-based STDP and dopamine-gated eligibility, Hebbian and homeostatic updates, cortical-column activity, oscillatory modulation, sparse episodic memory, capacity-limited working memory, predictive-coding components and a small synthetic gridworld.

## Try it

Use a CPU Python environment with PyTorch, NumPy and NetworkX.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -v
python demo.py
```

The demo runs only fixed synthetic pulse patterns and writes measured results under `docs/`. Install Matplotlib separately to render the optional chart (`python -m pip install matplotlib`, then `python demo.py --plot`).

## Verified component demonstration

I ran 12 synthetic component tests successfully. The fixed 24-neuron pulse example produced 60 observed spikes over 120 steps, and the separate stationary-input predictor and exact-cue memory checks produced the recorded values. See [reproducibility notes and measured CSVs](docs/REPRODUCIBILITY.md) for exact methods and limitations.

![Genuine synthetic component measurements](docs/genesis-synthetic-components.png)

## Source overview

- `genesis/neuron.py`, `genesis/synapse.py`: membrane and recurrent weight dynamics, controlled plasticity, and resizing.
- `genesis/cortical_column.py`, `genesis/thalamus.py`: recurrent cortical populations and synthetic-input gating.
- `genesis/hippocampus.py`, `genesis/memory.py`: sparse projections, episodic retrieval and memory state.
- `genesis/oscillations.py`, `genesis/neuromodulators.py`: modeled signal modulation.
- `genesis/predictive_coding.py`, `genesis/world_model.py`: local prediction updates.
- `genesis/gridworld.py`: an in-memory toy environment.
- `genesis/config.py`, `genesis/utils.py`: configuration and tensor utilities.

## Scope and limitations

I use biological terminology as inspiration for numerical mechanisms. The modules do not establish physiological fidelity, intelligence, consciousness, or language-model accuracy. I did not release the complete autonomous runner, device-input modules, data collectors, chat code, datasets, model state, credentials, or checkpoint files. The demonstration is not a full cognitive system and does not train an agent to control a physical environment.


