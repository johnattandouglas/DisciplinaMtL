"""LaTeX tables of the IJCNN paper from resultados/summary_<TASK>.csv (written by random_baselines.py).

  ../tables/random_results.tex   main text: gain of the k-NN over random neighbors (k = 1, 11, 30), in points (x100),
                                 * when p < 0.05 (Holm for the compared representations, uncorrected for the controls);
  ../tables/alignment.tex        supplementary: alignment with performance and percentile of the chosen source;
  ../tables/generalization.tex   supplementary: alignment on training datasets against test datasets (E5).
Usage: python tabelas.py resultados ../tables
"""
import sys
from pathlib import Path

import pandas as pd

TASKS = [("HPO", "HPO"), ("TABZILLA", "NN vs.\\ GBDT"), ("METAML", "MetaML"), ("IR", "IR")]
# groups of the scoping review: references (hand-crafted, pre-trained) and representations learned for meta-learning
# (2020 to 2025, by year); a rule separates the groups and the controls
GROUPS = [[("PyMFE", "PyMFE (hand-crafted)"), ("TabPFN", "TabPFN (pre-trained)")],
          [("Dida", "Dida"), ("D2V", "Dataset2Vec"), ("TRIO", "TRIO"), ("MetaBu", "MetaBu"), ("liltab", "liltab"),
           ("Zajko", "Zajko \\& Wo\\'znica")]]
ROWS = [r for g in GROUPS for r in g]
CTRL = [("Random", "Random representation"), ("Oracle", "Oracle (true performance)")]


def cell(r, d, p, sig=True):
    if r is None or pd.isna(r.get(d)):
        return "--"
    s = f"{100 * r[d]:+.1f}"
    return "$" + s + ("^{*}" if sig and r.get(p, 1) < 0.05 else "") + "$"


def num(r, d, p=None, fmt="{:.3f}"):
    if r is None or pd.isna(r.get(d)):
        return "--"
    return "$" + fmt.format(r[d]) + ("^{*}" if p and r.get(p, 1) < 0.05 else "") + "$"


def rules(rep):   # a rule before each group after the first and before the controls
    return rep in [g[0][0] for g in GROUPS[1:]] + [CTRL[0][0]]


def main(src, out):
    S = {t: pd.read_csv(Path(src) / f"summary_{t}.csv").set_index("rep") for t, _ in TASKS}
    get = lambda t, rep: S[t].loc[rep].to_dict() if rep in S[t].index else None
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    # main text: gain over random neighbors with the same k (k-NN only)
    K = ("1", "11", "30")
    head = " & ".join(f"\\multicolumn{{3}}{{c}}{{{lab}}}" for _, lab in TASKS)
    cm = "".join(f"\\cmidrule(lr){{{2 + 3 * j}-{4 + 3 * j}}}" for j in range(len(TASKS)))
    sub = " & ".join(["$k{=}1$ & $k{=}11$ & $k{=}30$"] * len(TASKS))
    L = ["\\begin{tabular}{l" + "rrr" * len(TASKS) + "}", "\\toprule", f" & {head} \\\\", cm,
         f"Representation & {sub} \\\\", "\\midrule"]
    base = []
    for t, _ in TASKS:
        q = S[t].loc["Oracle"]
        base += [f"{100 * (q[f'v{k}'] - q[f'd{k}']):.1f}" for k in K]
    L += ["\\textit{Random neighbors (value)} & " + " & ".join(base) + " \\\\", "\\midrule"]
    for rep, lab in ROWS + CTRL:
        if rules(rep):
            L.append("\\midrule")
        cells = []
        for t, _ in TASKS:
            r = get(t, rep)
            cells += [cell(r, f"d{k}", f"p{k}") for k in K]
        L.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (out / "random_results.tex").write_text("\n".join(L) + "\n", encoding="utf-8")

    # supplementary: alignment and percentile of the chosen source
    head = " & ".join(f"\\multicolumn{{2}}{{c}}{{{lab}}}" for _, lab in TASKS)
    cm = "".join(f"\\cmidrule(lr){{{2 + 2 * j}-{3 + 2 * j}}}" for j in range(len(TASKS)))
    A = ["\\begin{tabular}{l" + "rr" * len(TASKS) + "}", "\\toprule", f" & {head} \\\\", cm,
         "Representation & " + " & ".join(["Alignment & Percentile"] * len(TASKS)) + " \\\\", "\\midrule"]
    for rep, lab in ROWS + CTRL:
        if rules(rep):
            A.append("\\midrule")
        cells = []
        for t, _ in TASKS:
            r = get(t, rep)
            if r is None:
                cells += ["--", "--"]
                continue
            cells += [num(r, "ali", None if rep == "Random" else "p_ali"), f"{r['pct1']:.1f}"]
        A.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    A += ["\\bottomrule", "\\end{tabular}"]
    (out / "alignment.tex").write_text("\n".join(A) + "\n", encoding="utf-8")

    # supplementary: E5, alignment on training datasets against test datasets (sources: training datasets)
    G = ["\\begin{tabular}{l" + "rr" * len(TASKS) + "}", "\\toprule", f" & {head} \\\\", cm,
         "Representation & " + " & ".join(["Training & Test"] * len(TASKS)) + " \\\\", "\\midrule"]
    for rep, lab in ROWS + CTRL[:1]:
        if rules(rep):
            G.append("\\midrule")
        cells = []
        for t, _ in TASKS:
            r = get(t, rep)
            cells += [num(r, "ali_in", "p_gap"), num(r, "ali_out")]
        G.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    G += ["\\bottomrule", "\\end{tabular}"]
    (out / "generalization.tex").write_text("\n".join(G) + "\n", encoding="utf-8")

    # supplementary: distance metrics (distances.py), one row per distance and four columns per meta-task
    if all((Path(src) / f"distances_{t}.csv").exists() for t, _ in TASKS):
        D = {t: pd.read_csv(Path(src) / f"distances_{t}.csv") for t, _ in TASKS}
        names = list(dict.fromkeys(D["HPO"].dist))
        head = " & ".join(f"\\multicolumn{{4}}{{c}}{{{lab}}}" for _, lab in TASKS)
        cm = "".join(f"\\cmidrule(lr){{{2 + 4 * j}-{5 + 4 * j}}}" for j in range(len(TASKS)))
        sub = " & ".join(["Beat & Gain & Alig. & Chg."] * len(TASKS))
        T = ["\\begin{tabular}{l" + "rrrr" * len(TASKS) + "}", "\\toprule", f" & {head} \\\\", cm,
             f"Distance & {sub} \\\\", "\\midrule"]
        for d in names:
            cells = []
            for t, _ in TASKS:
                x = D[t][D[t].dist == d]
                beat = "/".join(str(int(((x[f"p{k}"] < 0.05) & (x[f"d{k}"] > 0)).sum())) for k in ("1", "11", "30"))
                cells += [beat, f"{100 * x['d1'].mean():+.1f}", f"{x['ali'].mean():.3f}",
                          "--" if d == "Euclidean" else f"{100 * x['chg1'].mean():.0f}\\%"]
            T.append(f"{d.replace('Minkowski-0.5', 'Minkowski ($p{=}0.5$)')} & " + " & ".join(cells) + " \\\\")
        T += ["\\bottomrule", "\\end{tabular}"]
        (out / "distances.tex").write_text("\n".join(T) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
