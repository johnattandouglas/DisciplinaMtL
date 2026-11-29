"""Fig. of the IJCNN paper: value of the k-NN against k on the three meta-tasks, for random neighbors, the random
representation, the mean and range of the compared representations, and the oracle.

Reads resultados/kcurve_<TASK>.csv (written by random_baselines.py).
Usage: python fig_random_k.py resultados ../img/random_k.pdf
Colors: categorical slots 1 and 2 of the reference palette (blue mean of the representations, orange oracle, OKLab
CVD separation >= 26),
ink for random neighbors and secondary gray for the random representation; the orange line is dotted (it is under 3:1
contrast on white, so line style carries its identity too).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif",
                     "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 8,
                     "mathtext.fontset": "stix", "axes.linewidth": 0.6})
INK, GRAY, BAND, BLUE, ORANGE, GRID = "#191919", "#666666", "#dcdcdc", "#257de0", "#f47230", "#e6e6e6"
PANELS = [("HPO", "HPO (optimization)", "1 $-$ ADTM"),
          ("TABZILLA", "NN vs. GBDT (algorithm selection)", "accuracy"),
          ("METAML", "MetaML (pipeline recommendation)", "accuracy of the pipeline")]
NOT_REPS = {"k", "random_neighbors", "Random", "Oracle"}
YLIM, YTICKS = (0.2, 1.03), [0.2, 0.4, 0.6, 0.8, 1.0]   # one scale for the three panels, so gaps compare across them


def main(src, out):
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.05))
    for ax, (task, title, ylab) in zip(axes, PANELS):
        c = pd.read_csv(Path(src) / f"kcurve_{task}.csv")
        others = [x for x in c.columns if x not in NOT_REPS]
        ax.fill_between(c.k, c[others].min(axis=1), c[others].max(axis=1), color=BAND, lw=0,
                        label="representations (range)", zorder=1)
        ax.plot(c.k, c["random_neighbors"], color=INK, lw=1.6, label="random neighbors", zorder=4)
        ax.plot(c.k, c["Random"], color=GRAY, lw=1.1, ls=(0, (4, 2)), label="random representation", zorder=3)
        ax.plot(c.k, c[others].mean(axis=1), color=BLUE, lw=1.4, label="representations (mean)", zorder=5)
        ax.plot(c.k, c["Oracle"], color=ORANGE, lw=1.6, ls=(0, (1, 1.4)), label="oracle (true performance)",
                zorder=2, clip_on=False)
        ax.set_ylim(*YLIM)
        ax.set_yticks(YTICKS)
        ax.set_xscale("log")
        ax.set_xticks([1, 3, 11, 30, 60])
        ax.set_xticklabels(["1", "3", "11", "30", "60"])
        ax.minorticks_off()
        ax.set_xlabel("number of neighbors $k$")
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=8)
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(length=2.5, width=0.6)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=5, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.02),
               handlelength=2.6, columnspacing=1.4)
    fig.tight_layout(pad=0.6, rect=(0.012, 0.1, 1, 1), w_pad=1.2)
    fig.savefig(out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
