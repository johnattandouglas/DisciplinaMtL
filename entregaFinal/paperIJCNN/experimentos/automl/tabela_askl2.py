"""LaTeX table of the Auto-sklearn 2.0 test (supplementary material of the IJCNN paper) from resultados/askl2_resumo.csv,
written by analisar_askl2.py. One panel per comparison (portfolio against a random portfolio, selector against a random
policy), one row per budget, and for each group (all datasets, in the meta-base, outside it) the mean difference in
accuracy points, the wins/losses of Auto-sklearn 2.0 and the Holm p over the three budgets.
Usage: python tabela_askl2.py resultados/askl2_resumo.csv <overleaf>/tables/automl.tex
"""
import sys

import pandas as pd

R = pd.read_csv(sys.argv[1])
GROUPS = ["all", "in meta-base", "outside"]
PANELS = [("ASKL2 - random portfolio", "Portfolio against a random portfolio"),
          ("ASKL2 - random policy", "Selector against a random policy")]


def p_fmt(p):
    return f"{p:.3f}" if p < 0.01 else f"{p:.2f}"


L = [r"\begin{tabular}{lrrrrrrrrr}", r"\toprule"]
for comp, title in PANELS:
    x = R[R.comparison == comp].set_index(["budget", "group"])
    ns = [int(x.loc[(30, g), "n"]) for g in GROUPS]
    L += [r"\multicolumn{10}{l}{\emph{" + title + r"}} \\",
          r" & \multicolumn{3}{c}{All ($n=%d$)} & \multicolumn{3}{c}{In the meta-base ($n=%d$)} & "
          r"\multicolumn{3}{c}{Outside it ($n=%d$)} \\" % tuple(ns),
          r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
          r"Budget" + r" & Diff. & W/L & Holm $p$" * 3 + r" \\", r"\midrule"]
    for b in (30, 60, 120):
        cells = []
        for g in GROUPS:
            r = x.loc[(b, g)]
            d = r.mean_diff_pts if abs(r.mean_diff_pts) >= 0.05 else 0.0   # no "-0.0"
            cells += [f"${d:+.1f}$" if d else "$0.0$",f"{int(r.wins)}/{int(r.losses)}", p_fmt(r.p_holm)]
        L.append(f"{b} s & " + " & ".join(cells) + r" \\")
    L.append(r"\midrule" if comp != PANELS[-1][0] else r"\bottomrule")
L.append(r"\end{tabular}")
open(sys.argv[2], "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
print("\n".join(L))
