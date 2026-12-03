"""Fig. of the IJCNN paper: distribution of the meta-target (the best configuration of each dataset) on each meta-task.

For each meta-task, the share of datasets on which each configuration is the best, with ties split equally among the
tied configurations: HPO (3,456 MLP configurations, ranked by share), NN vs. GBDT (16 algorithms) and MetaML (5
pipelines). One y scale for the three panels, so the concentration of the targets compares across meta-tasks.
Reads the meta-tasks of the ICML-2027 repository (meta-tasks/<task>/data).
Usage: python fig_metatargets.py "<path to ICML 2027>" ../img/metatargets.pdf
Colors: one series per panel, categorical slot 1 of the reference palette (blue), text in ink.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif",
                     "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 7,
                     "mathtext.fontset": "stix", "axes.linewidth": 0.6})
INK, BLUE, GRID = "#191919", "#257de0", "#e6e6e6"
TASKS = [("hpo", "Y_valid", "HPO", None), ("tabzilla", "Y", "NN vs. GBDT", "Algorithm"),
         ("metaml", "Y", "MetaML", "Pipeline"), ("imbalanced_regression", "Y", "Meta-IR", None),
         ("scaling_techniques", "Y", "Meta-Scaler", "Scaler")]
# Meta-Scaler: the scaling technique is chosen by the mean accuracy over the 12 classifiers (agg:Scaler view)
AGG = {"scaling_techniques": "Scaler"}
SHORT = {"onehot+varthr+scaler+SVC": "prep.+SVC", "onehot+varthr+scaler+DT": "prep.+DT", "LinearModel": "Linear",
         "FTTransformer": "FT-Transf.", "RandomForest": "RF", "DecisionTree": "DT", "MLP-rtdl": "MLP-rtdl"}


def shares(Y):
    best = np.isclose(Y, Y.max(axis=1, keepdims=True))
    return (best / best.sum(axis=1, keepdims=True)).sum(axis=0) / len(Y)


def main(root, out):
    root = Path(root)
    fig, axes = plt.subplots(1, len(TASKS), figsize=(7.1, 1.4),   # full text width (figure*)
                             gridspec_kw=dict(width_ratios=[1.1, 2.3, 0.85, 1.3, 0.95]), sharey=True)
    for ax, (t, resp, title, col) in zip(axes, TASKS):
        f = np.load(root / "meta-tasks" / t / "data" / "meta_task.npz", allow_pickle=False)
        Y = f[resp].astype(float)
        if t in AGG:
            g = pd.read_csv(root / "meta-tasks" / t / "data" / "config_grid.csv")[AGG[t]].astype(str)
            Y = np.column_stack([Y[:, (g == v).to_numpy()].mean(axis=1) for v in sorted(g.unique())])
        s = shares(Y)
        o = np.argsort(-s, kind="stable")
        if col is None:   # HPO and IR: too many configurations to name; ranked shares (log axis for HPO)
            ax.bar(np.arange(1, len(s) + 1), s[o], width=1.0 if len(s) > 100 else 0.8, color=BLUE, lw=0)
            if len(s) > 100:
                ax.set_xscale("log")
                ax.set_xlim(0.7, len(s) * 1.3)
                ax.set_xticks([1, 10, 100, 1000])
                ax.set_xticklabels(["1", "10", "100", "1k"])
                ax.minorticks_off()
            else:
                ax.set_xlim(0.3, len(s) + 0.7)
                ax.set_xticks([1, 20, len(s)])
            ax.set_xlabel(f"rank (of {len(s):,})", fontsize=6.5)
            ax.text(0.95, 0.95, f"{(s > 0).sum():,} are best\non some dataset", transform=ax.transAxes,
                    ha="right", va="top", color=INK, fontsize=6.5)
            ax.set_title(title, fontsize=7)
        else:
            g = pd.read_csv(root / "meta-tasks" / t / "data" / "config_grid.csv")[col].astype(str)
            g = np.array(sorted(g.unique())) if t in AGG else g.to_numpy()
            ax.bar(np.arange(len(s)), s[o], width=0.72, color=BLUE, lw=0)
            ax.set_xticks(np.arange(len(s)))
            ax.set_xticklabels([SHORT.get(g[i], g[i]) for i in o], rotation=60, ha="right", rotation_mode="anchor", fontsize=6.3)
            ax.set_xlim(-0.7, len(s) - 0.3)
            ax.set_title(title, fontsize=7)
        ax.set_ylim(0, 0.4)
        ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
        ax.set_yticklabels(["0", "10%", "20%", "30%", "40%"])
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(length=2, width=0.6, pad=1.5)
    axes[0].set_ylabel("datasets on which it is best")
    fig.tight_layout(pad=0.3, w_pad=0.6)
    fig.savefig(out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
