"""Generate genuine, reproducible component measurements on synthetic inputs."""
import argparse
import csv
from pathlib import Path

import torch

from genesis.config import Config
from genesis.cortical_column import CorticalSheet
from genesis.world_model import WorldModel
from genesis.hippocampus import Hippocampus


def measure():
    torch.set_num_threads(1)
    c = Config(initial_neurons=24, initial_columns=4, neurons_per_column=6,
               connection_sparsity=0.15, seed=42, device="cpu")
    sheet = CorticalSheet(c)
    raster, energy = [], []
    for t in range(120):
        drive = torch.zeros(24)
        # Every 12 steps a new six-neuron group receives a 4-step pulse.
        group = (t // 12) % 4
        if t % 12 < 4:
            drive[group * 6:(group + 1) * 6] = 1.15
        spikes = sheet.step(drive)
        sheet.learn()
        sheet.observe_columns(spikes)
        raster.append(spikes.clone().tolist())
        energy.append(float(sheet.synapses.w.sum()))
    predictor = WorldModel(c, n_sensory=8, n_concept=4)
    repeat_input = torch.tensor([1., 0., 1., 0., 1., 0., 1., 0.])
    errors = [predictor.predict_and_compare(repeat_input, torch.zeros(4)).error
              for _ in range(18)]
    memory = Hippocampus(c, n_input=8, code_size=64, k_active=8)
    patterns = torch.eye(8)[:4]
    for i, pattern in enumerate(patterns):
        memory.store(pattern, timestamp=i, salience=0.5)
    similarity = []
    for pattern in patterns:
        matches = dict((ep.timestamp, score) for ep, score in memory.retrieve(pattern, top_k=4))
        similarity.append([matches[i] for i in range(4)])
    return raster, energy, errors, similarity


def write_csv(out, raster, energy, errors, similarity):
    for name, header, rows in (
        ("pulse_response.csv", ["step", "weight_sum"]+[f"neuron_{i}" for i in range(24)],
         [[t, energy[t]]+raster[t] for t in range(len(raster))]),
        ("prediction_error.csv", ["step", "error"], list(enumerate(errors))),
        ("memory_similarity.csv", ["query", "episode_0", "episode_1", "episode_2", "episode_3"],
         [[i]+row for i, row in enumerate(similarity)]),
    ):
        with (out / name).open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(header); writer.writerows(rows)


def plot(out, raster, errors, similarity):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5),
                             gridspec_kw={"width_ratios": [1.5, 1.2, 1]})
    fig.patch.set_facecolor("#111827")
    for ax in axes:
        ax.set_facecolor("#192434")
        ax.tick_params(colors="#b6c2d1")
        ax.xaxis.label.set_color("#e5eaf0")
        ax.yaxis.label.set_color("#e5eaf0")
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#64748b")
    ax = axes[0]
    xs, ys = zip(*[(t, i) for t, row in enumerate(raster) for i, s in enumerate(row) if s])
    ax.scatter(xs, ys, s=7, color="#76dbbf", alpha=.94)
    ax.set(xlabel="Synthetic step", ylabel="Neuron", ylim=(-1,24), xlim=(-1,120))
    ax.set_title("A   Cortical pulse responses", loc="left", color="#e5eaf0", fontsize=14)
    ax = axes[1]
    ax.plot(range(len(errors)), errors, color="#ffbf44", marker=".", linewidth=2)
    ax.grid(alpha=0.15)
    ax.set(xlabel="Repeated input iteration", ylabel="Prediction error")
    ax.set_title("B   Local prediction update", loc="left", color="#e5eaf0", fontsize=14)
    ax = axes[2]
    ax.imshow(similarity, cmap="cividis", vmin=0, vmax=1)
    for r, row in enumerate(similarity):
        for i, v in enumerate(row):
            ax.text(i, r, f"{v:.2f}", ha="center", va="center", fontsize=11,
                    color="#111827" if v > .55 else "#f1f5f9")
    ax.set(xticks=range(4),yticks=range(4),xlabel="Stored episode",ylabel="Query pattern")
    ax.set_title("C   Sparse-memory similarity", loc="left", color="#e5eaf0", fontsize=14)
    fig.text(.055,.93,"GENESIS  /  SYNTHETIC CORE COMPONENTS",fontsize=21,weight="bold",color="#ffbf44")
    fig.text(.055,.865,"Measured component behavior • fixed CPU seed • no dataset or trained checkpoint",fontsize=13,color="#e5eaf0")
    fig.text(.055,.055,"A: 24-neuron recurrent sheet, pulsed inputs. B: repeated fixed binary pattern. C: four stored one-hot cues.",fontsize=11,color="#b6c2d1")
    fig.subplots_adjust(left=.065,right=.98,top=.75,bottom=.18,wspace=.40)
    fig.savefig(out / "genesis-synthetic-components.png", dpi=150, facecolor=fig.get_facecolor())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("docs"))
    parser.add_argument("--plot", action="store_true")
    opts = parser.parse_args()
    opts.out.mkdir(parents=True, exist_ok=True)
    raster, energy, errors, similarity = measure()
    write_csv(opts.out, raster, energy, errors, similarity)
    if opts.plot: plot(opts.out, raster, errors, similarity)
    print(f"Observed {int(sum(sum(row) for row in raster))} spikes over {len(raster)} fixed-input steps.")
    print(f"Repeated-input error: {errors[0]:.6f} to {errors[-1]:.6f}.")
    print("Exact-cue self-similarities:", [round(similarity[i][i], 6) for i in range(4)])


if __name__ == "__main__":
    main()
