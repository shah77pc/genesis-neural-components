# Reproducible component checks

This is a synthetic diagnostic of three selected numerical components, not a complete cognitive architecture test or a classification benchmark.

## Verification environment

On 2026-12-30, all 12 component tests passed with Python 3.12.13, PyTorch 2.8.0+cpu, NumPy 2.3.5, NetworkX 3.7 and Matplotlib 3.10.8. A repeated run in the shared environment reported 0.023 seconds of module-test execution, not a performance benchmark.

Run from the repository root:

```sh
python -m pip install -r requirements.txt
python -m unittest discover -v
# CSVs only (separate output directory):
python demo.py --out demo-results
# Optional PNG regeneration:
python -m pip install matplotlib
python demo.py --out demo-results --plot
```

The recorded environment above is historical, not a locked environment specification. `requirements.txt` gives minimum versions for PyTorch, NumPy and NetworkX; Matplotlib is an optional plotting dependency. Other Python/PyTorch versions, operating systems and hardware were not verified by the recorded run. Use the same CPU environment for close comparisons; do not assume byte-identical floating-point outputs or PNGs on a different stack.

The demo uses one CPU thread and fixed configuration seed 42. It uses no downloaded dataset, pretrained weights, device capture, file deserialization, or remote service.

## Measurements

**A. Pulse responsiveness.** I initialized a recurrent cortical sheet with 24 LIF neurons, four six-neuron columns, connection sparsity 0.15, and default dynamics. A six-neuron group received a current of 1.15 for four steps at the start of each 12-step interval; the chosen group rotated across the four columns. I called the actual cortical step, learning and observation routines at each of the 120 steps. The run recorded 60 spikes. The CSV records every neuron's binary response and the summed synaptic weight. This is a visualization of a controlled stimulus and response, not a learned classifier.

**B. Repeated-input prediction.** Separately, I repeated a fixed eight-element binary vector containing four ones, with zero concept input, across 18 calls to the world model. The reported prediction error declined from 0.350000 to approximately 0.000814. The model updates a running predictor, so the result is expected for a stationary input; it is not evidence of generalization to unseen sequences.

**C. Sparse-memory recall.** I stored four distinct one-hot vectors in a hippocampal memory configured with 8 inputs, 64 projection dimensions and 8 active code positions. Exact cues returned self-similarities of 1.0; the CSV also contains cross-cue similarities. These are exact-cue component checks, not evidence of biological accuracy, noise robustness or long-term memory performance.

- [Pulse response CSV](pulse_response.csv)
- [Prediction error CSV](prediction_error.csv)
- [Memory similarity CSV](memory_similarity.csv)

## Reading the CSV files and figure

All axes and quantities in this demonstration are synthetic model quantities. The step index is not measured elapsed time, membrane voltage, or a calibrated biological timestep; the stimulus and weights are model-scaled, with no physical unit inferred.

| Artifact | Columns and interpretation |
| --- | --- |
| `pulse_response.csv` / panel A | 120 rows. Zero-based `step` (0–119); `weight_sum` is the sum of the recurrent synapse tensor after that step's learning update (not metabolic energy, a loss, or a spike count); `neuron_0` through `neuron_23` are binary spike indicators from the cortical step. Add the 24 indicators across all rows to reproduce the 60-event raster total. |
| `prediction_error.csv` / panel B | 18 rows. Zero-based `step` (0–17) is the repeated-input call index; `error` is the scalar model output, 0.7 times mean absolute sensory prediction error plus 0.3 times mean absolute concept prediction error, evaluated before the running predictors update. It is neither a probability nor held-out accuracy. |
| `memory_similarity.csv` / panel C | Four rows. `query` is the zero-based exact-cue index; `episode_0` through `episode_3` are the matching stored episode scores. The score is the equal blend of cosine similarity and matching-bit fraction over the projected code. Shared inactive bits can raise that fraction, so off-diagonal scores are not probabilities or classification confidence. The diagonal appears as 1.0 to display precision (raw floating-point values are slightly above one). |

The published CSVs are the numerical record; the PNG is a visualization of those values. Panel A omits the recorded weight sum, panel B shows repeated stationary-input error (no unseen sequence), and panel C compares queries that were already stored (no corrupted or novel cues). None establishes physiological fidelity, generalization, independent memory capacity, or a trained classifier benchmark.

The test suite checks concrete behaviors including source-module imports, refractory timing, resizing, reward-gated eligibility, mask preservation, directional homeostasis, capacity/decay, sparse recall, synthetic gridworld transitions, modulation, predictive dimensions and cortical-sheet operation. It is not a comprehensive correctness or stability proof.

