"""Fig. of Section IV-C of the IJCNN paper: alignment of the distances with usefulness, per representation and meta-task.

Alignment: minus the Spearman correlation between the distance from a target to every source and the value of that
source's best configuration on the target, averaged over targets (0 for a random representation, positive when nearer
sources are better). Dot: Euclidean distance; bar: range over the eight distance metrics of distances.py; dotted line:
oracle; dashed line: random representation. One x scale for the four meta-tasks.
Reads resultados/distances_<TASK>.csv and resultados/summary_<TASK>.csv.
Usage: python fig_alignment.py resultados ../img/alignment.pdf
Colors: categorical slots 1 and 2 of the reference palette (blue representations, orange oracle), gray for the range
and the random representation; text in ink.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif",
                     "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 7,
                     "mathtext.fontset": "stix", "axes.linewidth": 0.6})
INK, GRAY, RANGE, BLUE, ORANGE, GRID = "#191919", "#666666", "#9a9a9a", "#257de0", "#f47230", "#e6e6e6"
TASKS = [("HPO", "HPO"), ("TABZILLA", "NN vs. GBDT"), ("METAML", "MetaML"), ("IR", "Meta-IR"),
         ("SCALING", "Meta-Scaler")]
REPS = [("PyMFE", "PyMFE"), ("TabPFN", "TabPFN"), ("Dida", "Dida"), ("D2V", "Dataset2Vec"), ("TRIO", "TRIO"),
        ("MetaBu", "MetaBu"), ("liltab", "liltab"), ("Zajko", "Zajko & Woźnica")]


def main(src, out):
    fig, axes = plt.subplots(1, len(TASKS), figsize=(7.1, 1.2), sharey=True)   # full width, under Fig. 2a
    ys = {r: len(REPS) - 1 - i for i, (r, _) in enumerate(REPS)}
    for ax, (t, title) in zip(axes, TASKS):
        D = pd.read_csv(Path(src) / f"distances_{t}.csv")
        S = pd.read_csv(Path(src) / f"summary_{t}.csv").set_index("rep")
        ax.axvline(0, color=GRID, lw=0.6, zorder=0)
        ax.axvline(S.loc["Random", "ali"], color=GRAY, lw=0.8, ls=(0, (3, 2)), zorder=1)
        ax.axvline(S.loc["Oracle", "ali"], color=ORANGE, lw=1.3, ls=(0, (1, 1.2)), zorder=1)
        for r, _ in REPS:
            x = D[D.rep == r]
            y = ys[r]
            if x.empty:   # MetaBu on MetaML: no distribution of good configurations in one-hot labels (caption: *)
                ax.text(0.05, y, "*", fontsize=9, color=INK, ha="center", va="center")
                continue
            ax.plot([x.ali.min(), x.ali.max()], [y, y], color=RANGE, lw=2.2, solid_capstyle="round", zorder=2)
            ax.plot(x[x.dist == "Euclidean"].ali, [y], "o", ms=3.2, color=BLUE, zorder=3)
        ax.set_xlim(-0.12, 1.05)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "0.5", "1"])
        ax.set_title(title, fontsize=7)
        ax.tick_params(length=2, width=0.6, pad=1.5, labelsize=6.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="x", color=GRID, lw=0.4, zorder=0)
    axes[0].set_yticks(list(ys.values()))
    axes[0].set_yticklabels([lab for _, lab in REPS], fontsize=6.5)
    axes[0].set_ylim(-0.7, len(REPS) - 0.3)
    h = [plt.Line2D([], [], marker="o", ls="", color=BLUE, ms=3.2),
         plt.Line2D([], [], color=RANGE, lw=2.2),
         plt.Line2D([], [], color=ORANGE, lw=1.3, ls=(0, (1, 1.2))),
         plt.Line2D([], [], color=GRAY, lw=0.8, ls=(0, (3, 2)))]
    fig.legend(h, ["Euclidean", "range over 8 metrics", "oracle", "random repr."], loc="lower center", ncol=4,
               frameon=False, fontsize=6.5, bbox_to_anchor=(0.55, -0.04), handlelength=2.0, columnspacing=1.6)
    fig.tight_layout(pad=0.3, rect=(0, 0.11, 1, 1), w_pad=1.0)
    fig.savefig(out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
