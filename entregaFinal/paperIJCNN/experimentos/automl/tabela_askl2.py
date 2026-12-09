"""LaTeX tables of the Auto-sklearn 2.0 test of the IJCNN paper for the four classification meta-tasks (HPO, NN vs.
GBDT, PIPES, Meta-Scaler), from resultados/askl2_resumo_tarefas.csv, written by analisar_askl2.py.
Supplementary table (first output): one panel per comparison (portfolio against a random portfolio, selector against
a random policy), one row per meta-task and budget, and for each group (all datasets, in the meta-base, outside it)
the mean difference in accuracy points, the wins/losses of Auto-sklearn 2.0 and the Holm p over the three budgets.
Main table (second output): one row per comparison and budget, two columns per meta-task with the mean difference on
all datasets and on those outside the meta-base, bold when its Holm p is below 0.05.
NEW is the revision macro of the paper (r"\bl", blue) for cells the authors have not reviewed yet; the cells added on
09/12/2026 (the meta-tasks other than HPO, and the column of the meta-task) were reviewed the same day, so NEW = "".
Usage: python tabela_askl2.py resultados/askl2_resumo_tarefas.csv <overleaf>/tables/automl.tex \
       <overleaf>/tables/automl_main.tex
"""
import sys

import pandas as pd

R = pd.read_csv(sys.argv[1])
GROUPS = ["all", "in meta-base", "outside"]
PANELS = [("ASKL2 - random portfolio", "Portfolio against a random portfolio", "Portfolio"),
          ("ASKL2 - random policy", "Selector against a random policy", "Selector")]
TASKS = [("hpo", "HPO"), ("tabzilla", r"NN vs.\ GBDT"), ("pipes", "PIPES"), ("scaling", "Meta-Scaler")]
BUDGETS = (30, 60, 120)
NEW = ""   # revision macro (r"\bl", blue) for new cells; "" once the authors have reviewed them


def mark(x, new):
    return f"{NEW}{{{x}}}" if new and NEW else str(x)


def p_fmt(p):
    return f"{p:.3f}" if 0.001 <= p < 0.01 else ("$<$0.001" if p < 0.001 else f"{p:.2f}")


def diff(r):
    d = r.mean_diff_pts if abs(r.mean_diff_pts) >= 0.05 else 0.0   # no "-0.0"
    return f"{d:+.1f}" if d else "0.0"


def row(comp, task, b, g):
    return R[(R.comparison == comp) & (R.tarefa == task) & (R.budget == b) & (R.group == g)].iloc[0]


# supplementary table
L = [r"\begin{tabular}{llrrrrrrrrr}", r"\toprule",
     r" & & \multicolumn{3}{c}{All} & \multicolumn{3}{c}{In the meta-base} & \multicolumn{3}{c}{Outside it} \\",
     r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
     mark("Meta-task", True) + r" & Budget" + r" & Diff. & W/L & Holm $p$" * 3 + r" \\"]
for comp, title, _ in PANELS:
    L += [r"\midrule", r"\multicolumn{11}{l}{\emph{" + title + r"}} \\"]
    for task, label in TASKS:
        new = task != "hpo"
        for j, b in enumerate(BUDGETS):
            cells = []
            for g in GROUPS:
                r = row(comp, task, b, g)
                cells += [f"${diff(r)}$", f"{int(r.wins)}/{int(r.losses)}", p_fmt(r.p_holm)]
            lab = mark(label, True) if j == 0 else ""
            L.append(f"{lab} & {b} s & " + " & ".join(mark(c, new) for c in cells) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
open(sys.argv[2], "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
print("\n".join(L))

# main table
M = [r"\begin{tabular}{@{}llrrrrrrrr@{}}", r"\toprule",
     r" & & " + " & ".join(r"\multicolumn{2}{c}{" + mark(lab, t != "hpo") + "}" for t, lab in TASKS) + r" \\",
     r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
     r" & Budget & " + " & ".join(mark(x, True) for x in ["All", "Out."] * 4) + r" \\", r"\midrule"]
for i, (comp, _, short) in enumerate(PANELS):
    for j, b in enumerate(BUDGETS):
        cells = []
        for task, _ in TASKS:
            for g in ("all", "outside"):
                r = row(comp, task, b, g)
                c = f"${diff(r)}$" if r.p_holm >= 0.05 else rf"{{\boldmath${diff(r)}$}}"
                cells.append(mark(c, task != "hpo"))
        M.append(f"{short if j == 0 else ''} & {b} s & " + " & ".join(cells) + r" \\")
    if i == 0:
        M.append(r"\midrule")
M += [r"\bottomrule", r"\end{tabular}"]
open(sys.argv[3], "w", encoding="utf-8", newline="\n").write("\n".join(M) + "\n")
print("\n".join(M))
