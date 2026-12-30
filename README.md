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

I ran 12 synthetic component tests successfully on 2026-12-30. With fixed CPU seed 42, the three separate checks produced these recorded results:

- **Pulse response:** 60 observed spikes from 24 neurons over 120 discrete steps ([measured raster](docs/pulse_response.csv)).
- **Stationary-input prediction:** prediction error fell from 0.350000 to about 0.000814 over 18 repeated inputs ([measured errors](docs/prediction_error.csv)). This checks adaptation to one fixed pattern, not generalization.
- **Exact-cue memory:** the four stored patterns had self-similarity approximately 1.0; cross-cue values ranged from 0.375 to 0.53125 ([measured similarities](docs/memory_similarity.csv)). This does not test noisy or unseen cues.

See the [demo source](demo.py) and [reproducibility notes](docs/REPRODUCIBILITY.md) for methods and limitations.

![Genuine synthetic component measurements](docs/genesis-synthetic-components.png)

## Source overview

- `genesis/neuron.py`, `genesis/synapse.py`: membrane and recurrent weight dynamics, controlled plasticity, and resizing.
- `genesis/cortical_column.py`, `genesis/thalamus.py`: recurrent cortical populations and synthetic-input gating.
- `genesis/hippocampus.py`, `genesis/memory.py`: sparse projections, episodic retrieval and memory state.
- `genesis/oscillations.py`, `genesis/neuromodulators.py`: modeled signal modulation.
- `genesis/predictive_coding.py`, `genesis/world_model.py`: local prediction updates.
- `genesis/gridworld.py`: an in-memory toy environment.
- `genesis/config.py`, `genesis/utils.py`: configuration and tensor utilities.

## Model units and neuron dynamics

In [the LIF population](genesis/neuron.py), each discrete step multiplies membrane state by its decay factor, adds input when the neuron is not refractory, clamps the lower bound, and checks for threshold crossing. A spike resets the state and starts a refractory countdown. The [default configuration](genesis/config.py) uses a threshold of 1.0, mean per-step decay of 0.9, reset of 0.0 and a five-step refractory period.

I use abstract simulation values for membrane state and input drive; they are not calibrated millivolts or physical currents. The configured step-to-time mapping is a model convention, not a measured physiological time scale. This LIF implementation does not solve Hodgkin–Huxley equations or model explicit voltage-gated sodium and potassium conductances.

## Scope and limitations

I use biological terminology as inspiration for numerical mechanisms. The modules do not establish physiological fidelity, intelligence, consciousness, or language-model accuracy. I did not release the complete autonomous runner, device-input modules, data collectors, chat code, datasets, model state, credentials, or checkpoint files. The demonstration is not a full cognitive system and does not train an agent to control a physical environment.


