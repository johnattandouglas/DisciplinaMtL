"""IJCNN figure: share of representations that beat the constant (Holm p<0.05) per meta-task, sorted by the margin H.

Data are the counts of Table I of the paper (ICML draft, Table headroom). Rows marked pending have counts still running.
Usage: python fig_margin_gain.py OUT.pdf
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif",
                     "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 8, "mathtext.fontset": "stix"})

# name, H, (wins 1-NN, total), (wins RF, total), pending
ROWS = [
    ("HPO", 0.85, (0, 14), (3, 14), False),
    ("PIPES", 0.23, (0, 14), (1, 14), False),
    ("IR", 0.35, (0, 14), (0, 14), False),
    ("Tune or not", 0.76, (0, 13), (0, 13), False),
    ("MetaML", 0.89, (2, 13), (3, 13), False),
    ("SCALING", 0.84, (7, 14), (12, 14), False),
    ("XGB", 0.42, (0, 14), (7, 14), False),
    ("LCBench", 0.23, (0, 14), (0, 14), False),
    ("TabRepo", 0.81, (1, 13), (11, 13), True),
    ("NN vs. GBDT", 0.50, (0, 13), (0, 13), True),
    ("HPO-B 5965", 0.40, (5, 13), (0, 13), True),
    ("HPO-B 5971", 0.48, (0, 13), (0, 13), True),
    ("HPO-B 5527", 0.66, (1, 13), (3, 13), True),
    ("AMLB", 0.34, (0, 13), (0, 13), True),
]
BLUE, RED = "#2f6fb5", "#8b1a1a"


def main(out):
    rows = sorted(ROWS, key=lambda r: (r[1], r[0]))
    x = range(len(rows))
    knn = [r[2][0] / r[2][1] for r in rows]
    rf = [r[3][0] / r[3][1] for r in rows]
    fig, ax = plt.subplots(figsize=(3.5, 2.45))
    small = sum(r[1] <= 0.35 for r in rows)
    ax.axvspan(-0.6, small - 0.5, color="0.92", zorder=0, linewidth=0)
    ax.text((small - 1) / 2, 0.93, "$H\\leq0.35$", ha="center", va="center", fontsize=7, color="0.35")
    w = 0.38
    ax.bar([i - w / 2 for i in x], knn, w, color=BLUE, label="1-NN", zorder=2)
    ax.bar([i + w / 2 for i in x], rf, w, color=RED, label="random forest", zorder=2)
    for i in x:  # a tick for zero, so an empty bar reads as "none" and not as missing
        for dx, v, c in ((-w / 2, knn[i], BLUE), (w / 2, rf[i], RED)):
            if v == 0:
                ax.plot([i + dx - w / 2.4, i + dx + w / 2.4], [0.006, 0.006], color=c, lw=1.2, zorder=3)
    dag = "$^\\dagger$"
    labels = [r[0] + (dag if r[4] else "") + f"  {r[1]:.2f}" for r in rows]
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=90, fontsize=6.5)
    ax.set_xlim(-0.6, len(rows) - 0.4)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Share of representations\nthat beat the constant")
    ax.set_xlabel("Meta-task and margin $H$ (sorted by $H$)", fontsize=7)
    ax.grid(axis="y", color="0.88", linewidth=0.5, zorder=1)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(0.36, 1.0))
    fig.tight_layout(pad=0.2)
    fig.savefig(out)


if __name__ == "__main__":
    main(sys.argv[1])
