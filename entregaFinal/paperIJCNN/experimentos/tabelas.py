"""LaTeX tables of the IJCNN paper from resultados/summary_<TASK>.csv (written by random_baselines.py).

  ../tables/random_results.tex  main text: gain over random neighbors (k = 1, 11, 30) and of the RF over the RF on the
                                random representation, in points (x100), * when Holm p < 0.05;
  ../tables/alignment.tex       supplementary: alignment with performance and percentile of the chosen source.
Usage: python tabelas.py resultados ../tables
"""
import sys
from pathlib import Path

import pandas as pd

TASKS = [("HPO", "HPO"), ("TABZILLA", "NN vs.\\ GBDT"), ("METAML", "MetaML")]
ROWS = [("PyMFE", "PyMFE"), ("ECoL", "ECoL"), ("D2V", "Dataset2Vec"), ("TabPFN", "TabPFN"), ("MetaBu", "MetaBu"),
        ("Dida", "Dida"), ("TRIO", "TRIO"), ("TabMF", "TabMF"), ("Zajko", "Zajko \\& Wo\\'znica"),
        ("AutoIRAD", "AutoIRAD"), ("Maldonado", "Maldonado et al."), ("liltab", "liltab"),
        ("ClustRecNet", "ClustRecNet"), ("FAST", "\\pname{} (ours)")]
CTRL = [("Random", "Random representation"), ("Oracle q", "Oracle $q$ (true targets)")]


def cell(r, d, p, sig=True):
    if r is None or pd.isna(r.get(d)):
        return "--"
    s = f"{100 * r[d]:+.1f}"
    return "$" + s + ("^{*}" if sig and r.get(p, 1) < 0.05 else "") + "$"


def main(src, out):
    S = {t: pd.read_csv(Path(src) / f"summary_{t}.csv").set_index("rep") for t, _ in TASKS}
    get = lambda t, rep: S[t].loc[rep].to_dict() if rep in S[t].index else None
    head = " & ".join(f"\\multicolumn{{4}}{{c}}{{{lab}}}" for _, lab in TASKS)
    cm = "".join(f"\\cmidrule(lr){{{2 + 4 * j}-{5 + 4 * j}}}" for j in range(len(TASKS)))
    sub = " & ".join(["$k{=}1$ & $k{=}11$ & $k{=}30$ & RF"] * len(TASKS))
    L = ["\\begin{tabular}{l" + "rrrr" * len(TASKS) + "}", "\\toprule", f" & {head} \\\\", cm,
         f"Representation & {sub} \\\\", "\\midrule"]
    base = []
    for t, _ in TASKS:
        q = S[t].loc["Oracle q"]
        f = S[t].loc["FAST"]
        base += [f"{100 * (q['v1'] - q['d1']):.1f}", f"{100 * (q['v11'] - q['d11']):.1f}",
                 f"{100 * (q['v30'] - q['d30']):.1f}", f"{100 * f['rf_random']:.1f}"]
    L.append("\\textit{Random baseline (value)} & " + " & ".join(base) + " \\\\")
    L.append("\\midrule")
    for rep, lab in ROWS:
        cells = []
        for t, _ in TASKS:
            r = get(t, rep)
            cells += [cell(r, "d1", "p1"), cell(r, "d11", "p11"), cell(r, "d30", "p30"), cell(r, "d_rf", "p_rf")]
        L.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    L.append("\\midrule")
    for rep, lab in CTRL:
        cells = []
        for t, _ in TASKS:
            r = get(t, rep)
            show_q = not (rep == "Oracle q" and t == "METAML")
            cells += ([cell(r, "d1", "p1"), cell(r, "d11", "p11"), cell(r, "d30", "p30")] if show_q else ["--"] * 3)
            cells.append("--")
        L.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "random_results.tex").write_text("\n".join(L) + "\n", encoding="utf-8")

    # supplementary: alignment and percentile of the chosen source
    head = " & ".join(f"\\multicolumn{{2}}{{c}}{{{lab}}}" for _, lab in TASKS)
    cm = "".join(f"\\cmidrule(lr){{{2 + 2 * j}-{3 + 2 * j}}}" for j in range(len(TASKS)))
    A = ["\\begin{tabular}{l" + "rr" * len(TASKS) + "}", "\\toprule", f" & {head} \\\\", cm,
         "Representation & " + " & ".join(["Alignment & Percentile"] * len(TASKS)) + " \\\\", "\\midrule"]
    for rep, lab in ROWS + CTRL:
        cells = []
        for t, _ in TASKS:
            r = get(t, rep)
            if r is None or (rep == "Oracle q" and t == "METAML"):
                cells += ["--", "--"]
                continue
            a = f"${r['ali']:.3f}" + ("^{*}" if r.get("p_ali", 1) < 0.05 and rep not in ("Random",) else "") + "$"
            cells += [a, f"{r['pct1']:.1f}"]
        A.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    A += ["\\bottomrule", "\\end{tabular}"]
    (Path(out) / "alignment.tex").write_text("\n".join(A) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
