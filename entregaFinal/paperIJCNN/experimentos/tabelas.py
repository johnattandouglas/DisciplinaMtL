"""LaTeX tables of the IJCNN paper from resultados/summary_<TASK>.csv (written by random_baselines.py).

  ../tables/random_results.tex   main text: gain of the k-NN over random neighbors (k = 1, 10, 30), in points (x100),
                                 * when p < 0.05 (Holm for the compared representations, uncorrected for the controls);
  ../tables/alignment.tex        supplementary: alignment with performance and percentile of the chosen source;
  ../tables/generalization.tex   supplementary: alignment on training datasets against test datasets (E5).
Usage: python tabelas.py resultados ../tables
"""
import sys
from pathlib import Path

import pandas as pd

TASKS = [("HPO", "HPO"), ("TABZILLA", "NN vs.\\ GBDT"), ("PIPES", "PIPES"), ("IR", "Meta-IR"),
         ("SCALING", "Meta-Scaler")]
# groups: the hand-crafted reference and the representations learned for meta-learning found by the scoping review
# (2020 to 2025, by year); a rule separates the groups and the controls
GROUPS = [[("PyMFE", "PyMFE (hand-crafted)")],
          [("D2V", "Dataset2Vec"), ("TRIO", "TRIO"), ("liltab", "liltab"),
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
    K = ("1", "10", "30")
    head = " & ".join(f"\\multicolumn{{3}}{{c}}{{{lab}}}" for _, lab in TASKS)
    cm = "".join(f"\\cmidrule(lr){{{2 + 3 * j}-{4 + 3 * j}}}" for j in range(len(TASKS)))
    sub = " & ".join(["$k{=}1$ & $k{=}10$ & $k{=}30$"] * len(TASKS))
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
                beat = "/".join(str(int(((x[f"p{k}"] < 0.05) & (x[f"d{k}"] > 0)).sum())) for k in ("1", "10", "30"))
                cells += [beat, f"{100 * x['d1'].mean():+.1f}", f"{x['ali'].mean():.3f}",
                          "--" if d == "Euclidean" else f"{100 * x['chg1'].mean():.0f}\\%"]
            T.append(f"{d.replace('Minkowski-0.5', 'Minkowski ($p{=}0.5$)')} & " + " & ".join(cells) + " \\\\")
        T += ["\\bottomrule", "\\end{tabular}"]
        (out / "distances.tex").write_text("\n".join(T) + "\n", encoding="utf-8")

    robustness_tables(Path(src), out, get)
    metaml_table(Path(src), out)
    ablation_table(Path(src), out)


def ablation_table(src, out):
    """Supplementary: target ablation (target_ablation.py). Gain over random neighbors, in points, of the k-NN with the
    real target vector and with three queries that ignore the target, mean over the compared representations, and the
    share of the 1-NN picks of the uniform query that fall on the ten most picked sources (hubs)."""
    if not all((src / f"target_ablation_{t}.csv").exists() for t, _ in TASKS):
        return
    reps = [r for r, _ in ROWS]
    K = ("1", "10", "30")
    modes = [("real", "Real"), ("uniform", "Unif."), ("permuted", "Other"), ("gaussian", "Gauss.")]
    head = " & ".join(f"\\multicolumn{{{len(modes)}}}{{c}}{{$k{{=}}{k}$}}" for k in K)
    cm = "".join(f"\\cmidrule(lr){{{3 + len(modes) * j}-{2 + len(modes) * (j + 1)}}}" for j in range(len(K)))
    sub = " & ".join([" & ".join(lab for _, lab in modes)] * len(K))
    A = ["\\begin{tabular}{lr" + "rrrr" * len(K) + "}", "\\toprule", f" & & {head} \\\\", cm,
         f"Meta-task & Hubs & {sub} \\\\", "\\midrule"]
    for t, lab in TASKS:
        d = pd.read_csv(src / f"target_ablation_{t}.csv")
        d = d[d.rep.isin(reps)]
        cells = [f"{100 * d.hub10.mean():.0f}\\%"]
        for k in K:
            for m, _ in modes:
                x = round((d[f"{m}{k}"] - d[f"rnd{k}"]).mean(), 1)
                cells.append("$0.0$" if x == 0 else f"${x:+.1f}$")
        A.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    A += ["\\bottomrule", "\\end{tabular}"]
    (out / "ablation.tex").write_text("\n".join(A) + "\n", encoding="utf-8")


def metaml_table(src, out):
    """Supplementary: MetaML, the meta-task with a 0/1 score that left the paper (gain over random neighbors at
    k = 1, 10, 30 in points, alignment, and alignment on training against test datasets)."""
    f = src / "summary_METAML.csv"
    if not f.exists():
        return
    S = pd.read_csv(f).set_index("rep")
    M = ["\\begin{tabular}{lrrrrrr}", "\\toprule",
         " & \\multicolumn{3}{c}{Gain over random neighbors} & & \\multicolumn{2}{c}{Alignment, sources: training} \\\\",
         "\\cmidrule(lr){2-4}\\cmidrule(lr){6-7}",
         "Representation & $k{=}1$ & $k{=}10$ & $k{=}30$ & Alignment & Training & Test \\\\", "\\midrule",
         "\\textit{Random neighbors (value)} & "
         + " & ".join(f"{100 * (S.loc['Oracle', f'v{k}'] - S.loc['Oracle', f'd{k}']):.1f}" for k in ("1", "10", "30"))
         + " & & & \\\\", "\\midrule"]
    for rep, lab in ROWS + CTRL:
        if rules(rep):
            M.append("\\midrule")
        r = S.loc[rep].to_dict() if rep in S.index else None
        cells = [cell(r, f"d{k}", f"p{k}") for k in ("1", "10", "30")]
        cells.append(num(r, "ali", None if rep == "Random" else "p_ali"))
        cells += ["--", "--"] if rep == "Oracle" else [num(r, "ali_in", "p_gap"), num(r, "ali_out")]
        M.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    M += ["\\bottomrule", "\\end{tabular}"]
    (out / "metaml.tex").write_text("\n".join(M) + "\n", encoding="utf-8")


def robustness_tables(src, out, get):
    """Supplementary tables of robustness.py: bootstrap intervals (R1), weighted k-NN (R2), groups (R3), null (R4)."""
    if not all((src / f"robust_{t}.csv").exists() for t, _ in TASKS):
        return
    R = {t: pd.read_csv(src / f"robust_{t}.csv").set_index("rep") for t, _ in TASKS}
    N = {t: pd.read_csv(src / f"robust_null_{t}.csv") for t, _ in TASKS}
    head = " & ".join(f"\\multicolumn{{1}}{{c}}{{{lab}}}" for _, lab in TASKS)
    # R1: gain at k = 1 with its 95% bootstrap interval, in points
    B = ["\\begin{tabular}{l" + "c" * len(TASKS) + "}", "\\toprule", f"Representation & {head} \\\\", "\\midrule"]
    for rep, lab in ROWS:
        if rules(rep):
            B.append("\\midrule")
        cells = []
        for t, _ in TASKS:
            if rep not in R[t].index:
                cells.append("--")
                continue
            r = R[t].loc[rep]
            cells.append(f"${100 * r['d1']:+.1f}$ [{100 * r['d1_lo']:+.1f}, {100 * r['d1_hi']:+.1f}]")
        B.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    B += ["\\bottomrule", "\\end{tabular}"]
    (out / "bootstrap.tex").write_text("\n".join(B) + "\n", encoding="utf-8")
    # R2: representations above random and mean gain, plain against weighted k-NN
    head2 = " & ".join(f"\\multicolumn{{2}}{{c}}{{{lab}}}" for _, lab in TASKS)
    cm = "".join(f"\\cmidrule(lr){{{2 + 2 * j}-{3 + 2 * j}}}" for j in range(len(TASKS)))
    W = ["\\begin{tabular}{l" + "cc" * len(TASKS) + "}", "\\toprule", f" & {head2} \\\\", cm,
         "$k$ & " + " & ".join(["Plain & Weighted"] * len(TASKS)) + " \\\\", "\\midrule"]
    for k in ("10", "30"):   # with k = 1 the weights do not matter
        cells = []
        for t, _ in TASKS:
            r = R[t]
            beat_w = int(((r[f"pw{k}"] < 0.05) & (r[f"w{k}"] > 0)).sum())
            s = [x for x in r.index]
            beat_p = sum(1 for rep in s if get(t, rep) and get(t, rep)[f"p{k}"] < 0.05 and get(t, rep)[f"d{k}"] > 0)
            cells += [f"{beat_p} ({100 * r[f'd{k}'].mean():+.1f})", f"{beat_w} ({100 * r[f'w{k}'].mean():+.1f})"]
        W.append(f"{k} & " + " & ".join(cells) + " \\\\")
    W += ["\\bottomrule", "\\end{tabular}"]
    (out / "weighted.tex").write_text("\n".join(W) + "\n", encoding="utf-8")
    # R4: representations above random under random representations of each dimension, at k = 1, 10, 30
    D = ["\\begin{tabular}{l" + "c" * len(TASKS) + "}", "\\toprule", f"Dimensions & {head} \\\\", "\\midrule"]
    for dim in sorted(N[TASKS[0][0]].dim.unique()):
        cells = []
        for t, _ in TASKS:
            x = N[t][N[t].dim == dim].set_index("k")
            cells.append("/".join(str(int(x.loc[k, "n_above"])) for k in (1, 10, 30)))
        D.append(f"{dim} & " + " & ".join(cells) + " \\\\")
    D += ["\\bottomrule", "\\end{tabular}"]
    (out / "nulldim.tex").write_text("\n".join(D) + "\n", encoding="utf-8")
    # R3: difference between the groups (learn from past results minus see no performance) and its permutation p
    if (src / "robust_groups.csv").exists():
        G = pd.read_csv(src / "robust_groups.csv")
        cols = [t for t, _ in TASKS] + ["pooled"]
        labs = [lab for _, lab in TASKS] + ["Pooled"]
        P = ["\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule", "Statistic & " + " & ".join(labs) + " \\\\",
             "\\midrule"]
        names = {"d1": "Gain, $k{=}1$", "d10": "Gain, $k{=}10$", "d30": "Gain, $k{=}30$", "ali": "Alignment"}
        for stat, lab in names.items():
            cells = []
            for c in cols:
                g = G[(G.stat == stat) & (G.task == c)].iloc[0]
                scale = 1 if stat == "ali" else 100
                fmt = "{:+.3f}" if stat == "ali" else "{:+.1f}"
                cells.append(f"${fmt.format(scale * g['diff'])}$ ({g['p']:.2f})")
            P.append(f"{lab} & " + " & ".join(cells) + " \\\\")
        P += ["\\bottomrule", "\\end{tabular}"]
        (out / "groups.tex").write_text("\n".join(P) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
