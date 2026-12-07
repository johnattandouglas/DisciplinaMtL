"""Fig. of the IJCNN paper: value of the k-NN against k on the three meta-tasks, for random neighbors, the random
representation, the mean and range of the compared representations, and the oracle.

Reads resultados/kcurve_<TASK>.csv (written by random_baselines.py) and, for the constant recommendation (the
configuration with the best mean over the other datasets, a thin dash-dot line in ink), resultados/reviewer_tasks.csv
(written by reviewer_checks.py).
Usage: python fig_random_k.py resultados ../img/random_k.pdf   (linear axis; --log for a log axis)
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
INK, GRAY, BAND, EDGE, BLUE, ORANGE, GRID = ("#191919", "#666666", "#c4c4c4", "#8c8c8c", "#257de0", "#f47230",
                                            "#e6e6e6")
PANELS = [("HPO", "HPO\n(optimization)", "1 $-$ ADTM"),   # name, then the description on a line below
          ("TABZILLA", "NN vs. GBDT\n(algorithm selection)", "accuracy"),
          ("PIPES", "PIPES\n(pipelines, classification)", "accuracy of the pipeline"),
          ("IR", "Meta-IR\n(pipelines, regression)", "relevance-based F1"),
          ("SCALING", "Meta-Scaler\n(scaling)", "accuracy")]
NOT_REPS = {"k", "random_neighbors", "Random", "Oracle"}
YLIM, YTICKS = (0.2, 1.03), [0.2, 0.4, 0.6, 0.8, 1.0]   # one scale for every panel, so gaps compare across them
# zoom insets (box in axes fraction, y limits) where the curves are too close for the common scale
ZOOM = {"HPO": ((0.2, 0.06, 0.78, 0.44), (0.78, 0.88)),
        "TABZILLA": ((0.2, 0.06, 0.78, 0.44), (0.83, 0.88)),
        "PIPES": ((0.2, 0.06, 0.78, 0.44), (0.68, 0.81)),
        "IR": ((0.2, 0.5, 0.78, 0.44), (0.21, 0.34)),
        "SCALING": ((0.2, 0.06, 0.78, 0.44), (0.818, 0.842))}


def series(ax, c, others, legend, thin=False, const=None):
    """Band (range) of the representations with its outline, random neighbors, random representation, constant
    recommendation, mean of the representations and oracle."""
    w = 0.75 if thin else 1.0
    lo, hi = c[others].min(axis=1), c[others].max(axis=1)
    lab = (lambda s: s) if legend else (lambda s: None)
    ax.fill_between(c.k, lo, hi, color=BAND, lw=0, label=lab("representations (range)"), zorder=1)
    ax.plot(c.k, lo, color=EDGE, lw=0.5 * w, zorder=1)
    ax.plot(c.k, hi, color=EDGE, lw=0.5 * w, zorder=1)
    ax.plot(c.k, c["random_neighbors"], color=INK, lw=1.2 * w, label=lab("random neighbors"), zorder=4)
    ax.plot(c.k, c["Random"], color=GRAY, lw=0.9 * w, ls=(0, (4, 2)), label=lab("random representation"), zorder=3)
    if const is not None:   # reference line: neutral ink, thin, dash-dot, so it reads as a level and not a series
        ax.axhline(const, color=INK, lw=0.7 * w, ls=(0, (6, 1.6, 1.2, 1.6)), label=lab("constant"), zorder=2)
    ax.plot(c.k, c[others].mean(axis=1), color=BLUE, lw=1.1 * w, label=lab("representations (mean)"), zorder=5)
    ax.plot(c.k, c["Oracle"], color=ORANGE, lw=1.4 * w, ls=(0, (1, 1.4)), label=lab("oracle (true performance)"),
            zorder=2, clip_on=thin)


KMAX = 30   # the paper tests k = 1, 10 and 30, so the figure stops at 30 too (author, 06/12/2026)


def set_x(ax, grid5, inset=False):
    """Log axis for the original k list; linear axis for the regular grid 1, 5, ..., KMAX."""
    if grid5:
        ticks = [1, 10, 30] if inset else [1, 10, 20, 30]
        ax.set_xlim(0, KMAX + 1)
    else:
        ax.set_xscale("log")
        ticks = [1, 11, 60] if inset else [1, 3, 11, 30, 60]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.minorticks_off()


def main(src, out, grid5=True):
    fig, axes = plt.subplots(1, len(PANELS), figsize=(7.1, 2.0))
    fc = Path(src) / "reviewer_tasks.csv"
    const = pd.read_csv(fc).set_index("task")["const"] if fc.exists() else {}
    for ax, (task, title, ylab) in zip(axes, PANELS):
        c = pd.read_csv(Path(src) / f"kcurve_{task}.csv")   # regular grid 1, 5, ..., 60 since 04/12/2026
        c = c[c.k <= KMAX]
        others = [x for x in c.columns if x not in NOT_REPS]
        series(ax, c, others, legend=True, const=const.get(task))
        if task in ZOOM:   # narrow range on the common scale: a zoom in the empty part of the panel shows the band
            box, ylim = ZOOM[task]
            ins = ax.inset_axes(box)
            series(ins, c, others, legend=False, thin=True, const=const.get(task))
            ins.set_ylim(*ylim)
            ins.set_yticks(ylim)
            set_x(ins, grid5, inset=True)
            ins.tick_params(labelsize=5, length=1.5, width=0.4, pad=1)
            for sp in ins.spines.values():
                sp.set_linewidth(0.4)
                sp.set_color(EDGE)
            ins.set_facecolor("white")
            ins.text(0.03, 0.95, "zoom", transform=ins.transAxes, fontsize=5, va="top", color=GRAY)
        ax.set_ylim(*YLIM)
        ax.set_yticks(YTICKS)
        set_x(ax, grid5)
        ax.set_xlabel("neighbors $k$")
        ax.set_ylabel(ylab, labelpad=1.5)
        ax.set_title(title, fontsize=7.5)
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(length=2.5, width=0.6)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=len(h), frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.02),
               handlelength=2.4, handletextpad=0.6, columnspacing=1.1)
    fig.tight_layout(pad=0.6, rect=(0.012, 0.1, 1, 1), w_pad=1.2)
    fig.savefig(out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], grid5="--log" not in sys.argv[3:])
