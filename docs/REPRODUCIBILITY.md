# Reproducible component checks

This is a synthetic diagnostic of three selected numerical components, not a complete cognitive architecture test or a classification benchmark.

## Verification environment

On 2026-12-30, all 12 component tests passed with Python 3.12.13, PyTorch 2.8.0+cpu, NumPy 2.3.5 NetworkX 3.7 and Matplotlib 3.10.8. A repeated run in the shared environment reported 0.023 seconds of module-test execution, not a performance benchmark.

Run from the repository root:

```sh
python -m unittest discover -v
python demo.py --plot
```

The demo uses one CPU thread and fixed configuration seed 42. It uses no downloaded dataset, pretrained weights, device capture, file deserialization, or remote service.

## Measurements

**A. Pulse responsiveness.** I initialized a recurrent cortical sheet with 24 LIF neurons, four six-neuron columns, connection sparsity 0.15, and default dynamics. A six-neuron group received a current of 1.15 for four steps at the start of each 12-step interval; the chosen group rotated across the four columns. I called the actual cortical step, learning and observation routines at each of the 120 steps. The run recorded 60 spikes. The CSV records every neuron's binary response and the summed synaptic weight. This is a visualization of a controlled stimulus and response, not a learned classifier.

**B. Repeated-input prediction.** Separately, I repeated a fixed eight-element binary vector containing four ones, with zero concept input, across 18 calls to the world model. The reported prediction error declined from 0.350000 to approximately 0.000814. The model updates a running predictor, so the result is expected for a stationary input; it is not evidence of generalization to unseen sequences.

**C. Sparse-memory recall.** I stored four distinct one-hot vectors in a hippocampal memory configured with 8 inputs, 64 projection dimensions and 8 active code positions. Exact cues returned self-similarities of 1.0; the CSV also contains cross-cue similarities. These are exact-cue component checks, not evidence of biological accuracy, noise robustness or long-term memory performance.

- [Pulse response CSV](pulse_response.csv)
- [Prediction error CSV](prediction_error.csv)
- [Memory similarity CSV](memory_similarity.csv)

The test suite checks concrete behaviors including source-module imports, refractory timing, resizing, reward-gated eligibility, mask preservation, directional homeostasis, capacity/decay, sparse recall, synthetic gridworld transitions, modulation, predictive dimensions and cortical-sheet operation. It is not a comprehensive correctness or stability proof.

