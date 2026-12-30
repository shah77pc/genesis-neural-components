# GENESIS components

A source-only PyTorch collection for exploring local learning and stateful neural computation. This release selects numerical modules from a larger research workspace. Its recorded demonstration runs three separate checks with fixed synthetic inputs.

## Navigate the components

```mermaid
flowchart LR
  C["Config + tensor utilities<br/>config.py · utils.py"] --> N["LIF populations<br/>neuron.py"]
  C --> S["Masked recurrent synapses<br/>synapse.py"]
  N --> CC["Cortical sheet<br/>cortical_column.py"]
  S --> CC
  H["Sparse episodic coding<br/>hippocampus.py"] --- M["Memory state<br/>memory.py"]
  P["Predictive coding<br/>predictive_coding.py"] --- W["World model<br/>world_model.py"]
  T["Input gating<br/>thalamus.py"] --- CC
  O["Oscillations<br/>oscillations.py"] --- CC
  D["Neuromodulation<br/>neuromodulators.py"] --- S
  G["Synthetic environment<br/>gridworld.py"]
```

This is a map of the released source, not an execution graph for one integrated demo. The modules include vectorized leaky integrate-and-fire (LIF) neurons; masked recurrent synapses with trace-based STDP, dopamine-gated eligibility, Hebbian and homeostatic updates; cortical-column activity; oscillatory modulation; sparse episodic and capacity-limited working memory; predictive-coding components; and a small in-memory gridworld.

## Run the three checks

Use a CPU Python environment with PyTorch, NumPy and NetworkX. From the repository root:

```sh
python -m pip install -r requirements.txt
python -m unittest discover -v
python demo.py
```

The demo writes CSV results under `docs/`. To render its optional chart, install Matplotlib and run `python demo.py --plot`. For a separate output directory, use `python demo.py --out demo-results --plot`.

The recorded run used CPU seed 42. Twelve component tests passed on 2026-12-30. The figure below displays actual values from the committed CSVs, not model architecture or a benchmark score.

![Three synthetic component checks: a spike raster by discrete step and neuron, prediction error by repeated-input iteration, and exact-cue similarity by stored episode and query](docs/genesis-synthetic-components.png)

| Figure panel | Actual entry point | Recorded observation | Data |
| --- | --- | --- | --- |
| A · Pulse response | `CorticalSheet.step`, `learn`, `observe_columns` | 60 spikes from 24 neurons over 120 discrete steps of rotating pulses | [Pulse raster and weight sum](docs/pulse_response.csv) |
| B · Running prediction | `WorldModel.predict_and_compare` | Error fell from 0.350000 to about 0.000814 over 18 repetitions of one fixed input | [Prediction errors](docs/prediction_error.csv) |
| C · Exact-cue retrieval | `Hippocampus.store`, `retrieve` | Four stored patterns retrieved themselves at approximately 1.0 similarity; cross-cue scores ranged from 0.375 to 0.53125 | [Similarity matrix](docs/memory_similarity.csv) |

Panel B measures adaptation to one stationary pattern. Panel C tests stored cues, without noisy or unseen queries. See the [demo source](demo.py) and [reproducibility notes](docs/REPRODUCIBILITY.md) for inputs, column definitions, environment and test scope.

## Read the dynamics

In the [LIF population](genesis/neuron.py), each discrete step decays membrane state, adds input outside refractory periods, clamps its lower bound, and checks for a threshold crossing. A spike resets the state and starts a refractory countdown. The [default configuration](genesis/config.py) sets threshold 1.0, mean per-step decay 0.9, reset 0.0 and a five-step refractory period.

Membrane state and input drive use abstract simulation values, not calibrated millivolts or physical currents. The step-to-time mapping is a model convention. This LIF implementation does not solve Hodgkin–Huxley equations or model explicit voltage-gated sodium and potassium conductances.

The published demonstration covers selected numerical components with fixed synthetic inputs. The full research workspace, device-input code, data collectors, datasets, model state and checkpoints are outside this release. The [reproducibility notes](docs/REPRODUCIBILITY.md) document the measurements and their limits.
