"""LaTeX tables of the IJCNN paper from resultados/summary_<TASK>.csv (written by random_baselines.py).

  ../tables/random_results.tex   main text (Table II): gain of the k-NN over random neighbors (k = 1, 10, 30), in
                                 points (x100), bold above and dagger below the random representations when p < 0.05 (Holm
                                 for the compared representations, uncorrected for the controls), with the constant
                                 recommendation as a control row (resultados/reviewer_tasks.csv);
  ../tables/nested.tex, seeds.tex, power.tex   supplementary: checks of reviewer_checks.py (nested k against the
                                 constant, warm-start with the best of k seeds, power of the test);
  ../tables/hpob.tex             supplementary: the gain table on three search spaces of HPO-B;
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
          [("D2V", "Dataset2Vec"), ("TRIO", "TRIO"), ("MetaBu", "MetaBu"), ("liltab", "liltab"),
           ("Zajko", "Zajko \\& Wo\\'znica")]]
ROWS = [r for g in GROUPS for r in g]
CTRL = [("Random", "Random representation"), ("Oracle", "Oracle (true performance)")]
# the oracle reads the results of the target, so it only marks the room for improvement and is never marked as
# above random (author, 07/12/2026); the random representation is the control of the null
NOTEST = ("Random", "Oracle")
NAN = float("nan")
# macro around new rows while the authors review them (e.g. "\\bl", blue, defined in main.tex and
# supplementary.tex); empty after the review of 07/12/2026, so every row prints in black
NEW = ""   # revision macro (blue, "\\bl", for changes the authors have not reviewed yet; "" after they do)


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

    # main text: gain over random neighbors with the same k (k-NN only), with the constant recommendation as a control
    extra, ns = check_rows(Path(src), S)
    (out / "random_results.tex").write_text("\n".join(gain_table(S, TASKS, consts(Path(src)), ns, extra)) + "\n",
                                            encoding="utf-8")
    mechanism_table(Path(src), out)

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
            cells += [num(r, "ali", None if rep in NOTEST else "p_ali"), f"{r['pct1']:.1f}"]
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
    reviewer_tables(Path(src), out)
    hpob_table(Path(src), out)
    check_tables(Path(src), out)
    bo_table(Path(src), out)
    curve_table(Path(src), out)


def pp(x, nd=1, sign=True):
    """x in points (x100) with nd decimals, and 0.0 without a sign."""
    v = round(100 * x, nd)
    return f"{0:.{nd}f}" if v == 0 else (f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}")


def consts(src, tag=""):
    """Value of the constant recommendation per meta-task (reviewer_checks.py), or None before that script runs."""
    f = src / f"reviewer_tasks{tag}.csv"
    return pd.read_csv(f).set_index("task")["const"].to_dict() if f.exists() else None


def red(x):
    """x inside the revision macro NEW (red while the authors review it), or x itself when NEW is empty."""
    return f"{NEW}{{{x}}}" if NEW else str(x)


def gain_table(S, tasks, const=None, n=None, extra=None, mark=True):
    """Gain of the k-NN on each representation over random neighbors with the same k (k = 1, 10, 30), in points,
    one block of columns per meta-task. Rows (order asked by the authors, 07/12/2026): the oracle and the constant
    recommendation (best on average, no test), the representations, then the random baselines, namely the random
    representation and the value of random neighbors. n: number of datasets per meta-task, shown in the header;
    extra: rows appended after a rule (Table II: checks of reviewer_checks.py and the power of the test)."""
    K = ("1", "10", "30")
    head = " & ".join(f"\\multicolumn{{3}}{{c}}{{{lab}}}" for t, lab in tasks)
    cm = "".join(f"\\cmidrule(lr){{{2 + 3 * j}-{4 + 3 * j}}}" for j in range(len(tasks)))
    sub = " & ".join(["$k{=}1$ & $k{=}10$ & $k{=}30$"] * len(tasks))
    L = ["\\begin{tabular}{l" + "rrr" * len(tasks) + "}", "\\toprule", f" & {head} \\\\"]
    if n:   # n on its own line, so that the names of the meta-tasks do not widen the last column of each block
        L.append(" & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{$n{{=}}{n[t]}$}}" for t, _ in tasks) + " \\\\")
    L += [cm, f"Representation & {sub} \\\\", "\\midrule"]
    base = {t: {k: S[t].loc["Oracle", f"v{k}"] - S[t].loc["Oracle", f"d{k}"] for k in K} for t, _ in tasks}

    def row(rep, lab):
        cells = []
        for t, _ in tasks:
            for k in K:
                if rep not in S[t].index:
                    cells.append("--")
                    continue
                r = S[t].loc[rep]
                above = r[f"v{k}"] > S[t].loc["Random", f"null_mean{k}"]
                cells.append(bold_mark(pp(r[f'd{k}']), NAN if rep == "Oracle" else r[f'p{k}'], above))
        return f"{lab} & " + " & ".join(cells) + " \\\\"

    # first row: the value of random neighbors, the reference of every gain below (author, 07/12/2026)
    lab = "\\textit{Random neighbors (value)}"   # mark=False: HPO-B, already reviewed by the authors
    L += [(red(lab) if mark else lab) + " & " +" & ".join(pp(base[t][k], sign=False) for t, _ in tasks for k in K)
          + " \\\\", "\\midrule"]
    L.append(row("Oracle", dict(CTRL)["Oracle"]))
    if const and all(t in const for t, _ in tasks):
        L.append("Constant (best on average) & "
                 + " & ".join(f"${pp(const[t] - base[t][k])}$" for t, _ in tasks for k in K) + " \\\\")
    L.append(row("Random", dict(CTRL)["Random"]))   # with the references, after the constant (author, 07/12/2026)
    L.append("\\midrule")   # no rule between PyMFE and the learned representations (author, 07/12/2026)
    for g in GROUPS:
        L += [row(rep, lab) for rep, lab in g]
    if extra:
        L += ["\\midrule"] + extra
    L += ["\\bottomrule", "\\end{tabular}"]
    return L


def check_rows(src, S):
    """Rows of Table II under its gains, each counting how many of the six representations beat the random
    representations (p < 0.05 after Holm and above their mean): with the k of the column (the bold cells above), with
    the warm-start scored by the best of its k seeds (with k = 1 the single seed is the k-NN, so the count repeats the
    first row), and with k chosen by nested cross-validation (one count per meta-task, since k is chosen); then the
    smallest distance from the centre of the null that the test rejects at 5% (two-sided), in points. Also returns n
    per meta-task."""
    f = src / "reviewer_tasks.csv"
    if not f.exists():
        return None, None
    T = pd.read_csv(f).set_index("task")
    R = {t: pd.read_csv(src / f"reviewer_{t}.csv").set_index("rep") for t, _ in TASKS}
    reps = [r for r, _ in ROWS]
    fixed, nest, seed, mde = [], [], [], []
    for t, _ in TASKS:
        x = R[t].loc[reps]
        s = S[t].loc[reps]
        fk = {k: int(((s[f"p{k}"] < 0.05) & (s[f"v{k}"] > S[t].loc["Random", f"null_mean{k}"])).sum())
              for k in ("1", "10", "30")}
        fixed += [red(fk[k]) for k in ("1", "10", "30")]
        c = int(((x.p_nested < 0.05) & (x.nested > T.loc[t, "null_nested"])).sum())
        nest.append(f"\\multicolumn{{3}}{{c}}{{{c}}}")
        seed.append(red(fk["1"]))
        for k in (10, 30):
            seed.append(str(int(((x[f"p_seed{k}"] < 0.05) & (x[f"seed{k}"] > T.loc[t, f"null_seed{k}"])).sum())))
        mde += [f"{100 * T.loc[t, f'mde05_k{k}']:.1f}" for k in (1, 10, 30)]
    rows = [red("Wins of 6, fixed $k$") + " & " + " & ".join(fixed) + " \\\\",
            red("Wins of 6, best of $k$ seeds") + " & " + " & ".join(seed) + " \\\\",
            "Detectable gain & " + " & ".join(mde) + " \\\\"]
    return rows, {t: int(T.loc[t, "n"]) for t, _ in TASKS}


def mechanism_table(src, out):
    """Main text (Table III): why random is hard to beat, one row per meta-task. Alignment (minus the Spearman
    correlation between the distance to each source and the value of its best configuration on the target) and
    percentile of the source picked by the 1-NN (0 = best source, 50 = a random one), mean over the six representations
    and value of the oracle (resultados/summary_<T>.csv); gain over random neighbors at k = 1, in points, with the real
    target vector and with three random vectors in its place, mean over the six representations, and the share of the
    1-NN picks of the uniform vector that fall on its ten most picked sources (target_ablation_<T>.csv)."""
    if not all((src / f"target_ablation_{t}.csv").exists() for t, _ in TASKS):
        return
    reps = [r for r, _ in ROWS]
    modes = [("real", "Real"), ("uniform", "Unif."), ("permuted", "Other"), ("gaussian", "Gauss.")]
    A = ["\\begin{tabular}{lrrrrrrrrr}", "\\toprule",
         " & \\multicolumn{2}{c}{" + str("Alignment") + "} & \\multicolumn{2}{c}{" + str("Percentile") + "} & "
         "\\multicolumn{4}{c}{" + str("Target vector, $k{=}1$") + "} & \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-9}",
         "Meta-task & " + " & ".join(str(x) for x in ["Mean", "Oracle", "Mean", "Oracle"] + [l for _, l in modes]
                                     + ["Top 10"]) + " \\\\", "\\midrule"]
    for t, lab in TASKS:
        S = pd.read_csv(src / f"summary_{t}.csv").set_index("rep")
        d = pd.read_csv(src / f"target_ablation_{t}.csv")
        d = d[d.rep.isin(reps)]
        cells = [f"{S.loc[reps, 'ali'].mean():.2f}", f"{S.loc['Oracle', 'ali']:.2f}",
                 f"{S.loc[reps, 'pct1'].mean():.0f}", f"{S.loc['Oracle', 'pct1']:.0f}"]
        for m, _ in modes:
            x = round((d[f"{m}1"] - d["rnd1"]).mean(), 1)
            cells.append("$0.0$" if x == 0 else f"${x:+.1f}$")
        cells.append(f"{100 * d.hub10.mean():.0f}\\%")
        A.append(f"{lab} & " + " & ".join(str(c) for c in cells) + " \\\\")
    A += ["\\bottomrule", "\\end{tabular}"]
    (out / "mechanism.tex").write_text("\n".join(A) + "\n", encoding="utf-8")


def bold_mark(v, p, above):   # Table II and HPO-B: bold above the random representations, dagger below, p < 0.05
    if pd.isna(p) or p >= 0.05:
        return f"${v}$"
    return f"{{\\boldmath${v}$}}" if above else f"${v}^{{\\dagger}}$"


def mark(p, above):   # * above the random representations, dagger below them, p < 0.05
    return "" if pd.isna(p) or p >= 0.05 else ("^{*}" if above else "^{\\dagger}")


def reviewer_tables(src, out):
    """Supplementary: checks asked by the simulated review (reviewer_checks.py).
    nested.tex: k-NN with k chosen by nested validation minus the constant recommendation, in points, with its 95%
                bootstrap interval over targets; mark: test against random representations under the same choice;
    seeds.tex:  warm-start, best of the k seeds passed by the k nearest sources minus the exact expectation for k
                random sources, in points, at k = 10 and 30; mark: test against random representations;
    power.tex:  smallest distance from the centre of the null that the test of the paper rejects, in points."""
    f = src / "reviewer_tasks.csv"
    if not f.exists():
        return
    T = pd.read_csv(f).set_index("task")
    R = {t: pd.read_csv(src / f"reviewer_{t}.csv").set_index("rep") for t, _ in TASKS}
    head = " & ".join(f"\\multicolumn{{2}}{{c}}{{{lab}}}" for _, lab in TASKS)
    cm = "".join(f"\\cmidrule(lr){{{2 + 2 * j}-{3 + 2 * j}}}" for j in range(len(TASKS)))
    N = ["\\begin{tabular}{l" + "rr" * len(TASKS) + "}", "\\toprule", f" & {head} \\\\", cm,
         "Representation & " + " & ".join(["Diff. & 95\\% CI"] * len(TASKS)) + " \\\\", "\\midrule",
         "\\textit{Constant (value)} & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{pp(T.loc[t, 'const'], sign=False)}}}"
                                                     for t, _ in TASKS) + " \\\\", "\\midrule"]
    Sd = ["\\begin{tabular}{l" + "rr" * len(TASKS) + "}", "\\toprule", f" & {head} \\\\", cm,
          "Representation & " + " & ".join(["$k{=}10$ & $k{=}30$"] * len(TASKS)) + " \\\\", "\\midrule",
          "\\textit{Random sources (value)} & " + " & ".join(f"{pp(T.loc[t, f'rnd_seed{k}'], sign=False)}"
                                                           for t, _ in TASKS for k in (10, 30)) + " \\\\", "\\midrule"]
    for rep, lab in ROWS + CTRL:
        if rules(rep):
            N.append("\\midrule")
            Sd.append("\\midrule")
        cn, cs = [], []
        for t, _ in TASKS:
            r = R[t].loc[rep]
            cn += [f"${pp(r['d_const'])}{mark(NAN if rep == 'Oracle' else r['p_nested'], r['nested'] > T.loc[t, 'null_nested'])}$",
                   f"$[{pp(r['d_const_lo'])}, {pp(r['d_const_hi'])}]$"]
            cs += [f"${pp(r[f'dseed{k}'], 2)}{mark(NAN if rep == 'Oracle' else r[f'p_seed{k}'], r[f'seed{k}'] > T.loc[t, f'null_seed{k}'])}$"
                   for k in (10, 30)]
        N.append(f"{lab} & " + " & ".join(cn) + " \\\\")
        Sd.append(f"{lab} & " + " & ".join(cs) + " \\\\")
    N += ["\\bottomrule", "\\end{tabular}"]
    Sd += ["\\bottomrule", "\\end{tabular}"]
    (out / "nested.tex").write_text("\n".join(N) + "\n", encoding="utf-8")
    (out / "seeds.tex").write_text("\n".join(Sd) + "\n", encoding="utf-8")
    # power, with the HPO-B spaces when reviewer_checks.py ran on them (--tag _HPOB)
    rows = [(t, lab, T) for t, lab in TASKS]
    fh = src / "reviewer_tasks_HPOB.csv"
    if fh.exists():
        TH = pd.read_csv(fh).set_index("task")
        rows += [(t, f"HPO-B, {lab}", TH) for t, lab in HPOB if t in TH.index]
    P = ["\\begin{tabular}{lr" + "rr" * 3 + "}", "\\toprule",
         " & & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{$k{{=}}{k}$}}" for k in (1, 10, 30)) + " \\\\",
         "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}",
         "Meta-task & Datasets & " + " & ".join(["5\\% & Holm"] * 3) + " \\\\", "\\midrule"]
    for t, lab, X in rows:
        P.append(f"{lab} & {int(X.loc[t, 'n'])} & "
                 + " & ".join(f"{100 * X.loc[t, f'mde{a}_k{k}']:.2f}" for k in (1, 10, 30) for a in ("05", "01"))
                 + " \\\\")
    P += ["\\bottomrule", "\\end{tabular}"]
    (out / "power.tex").write_text("\n".join(P) + "\n", encoding="utf-8")


HPOB = [("HPOB5965", "ranger"), ("HPOB5971", "XGBoost"), ("HPOB5527", "SVM")]


def check_tables(src, out):
    """Supplementary (simulated ICML review, 07/12/2026): poscontrol.tex, the oracle mixed with random vectors
    (positive_control.py), gain over random neighbors and share of draws the test detects, per meta-task and k, plus
    the alignment of each mixture; equiv.tex, the equivalence reading of the bootstrap intervals and the margin of the
    oracle over the constant (equivalence.py)."""
    f, g = src / "positive_control_summary.csv", src / "equivalence.csv"
    if f.exists():
        P = pd.read_csv(f)
        ws = [0.0, 0.5, 0.7, 0.8, 1.0]
        head = " & ".join(f"\\multicolumn{{3}}{{c}}{{{lab}}}" for _, lab in TASKS)
        cm = "".join(f"\\cmidrule(lr){{{2 + 3 * j}-{4 + 3 * j}}}" for j in range(len(TASKS)))
        sub = " & ".join(["$k{=}1$ & $k{=}10$ & $k{=}30$"] * len(TASKS))
        L = ["\\begin{tabular}{l" + "rrr" * len(TASKS) + "}", "\\toprule", f" & {head} \\\\", cm,
             f"Noise $w$ & {sub} \\\\"]
        get = lambda t, w, k, c: P[(P.task == t) & ((P.w - w).abs() < 1e-9) & (P.k == k)][c].iloc[0]
        for title, col, fmt in (("Gain over random neighbors (pp)", "gain", lambda x: f"${pp(x)}$"),
                                ("Draws detected (\\%)", "detected", lambda x: f"{100 * x:.0f}")):
            L += ["\\midrule", f"\\multicolumn{{{1 + 3 * len(TASKS)}}}{{l}}{{\\emph{{{title}}}}} \\\\"]
            for w in ws:
                L.append(f"{w:g} & " + " & ".join(fmt(get(t, w, k, col)) for t, _ in TASKS for k in (1, 10, 30))
                         + " \\\\")
        L += ["\\midrule", f"\\multicolumn{{{1 + 3 * len(TASKS)}}}{{l}}{{\\emph{{Alignment}}}} \\\\"]
        for w in ws:
            L.append(f"{w:g} & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{get(t, w, 1, 'ali'):.2f}}}" for t, _ in TASKS)
                     + " \\\\")
        L += ["\\bottomrule", "\\end{tabular}"]
        (out / "poscontrol.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    if g.exists():
        E = pd.read_csv(g).set_index(["task", "k"])
        head = " & ".join(f"\\multicolumn{{4}}{{c}}{{$k{{=}}{k}$}}" for k in (1, 10, 30))
        cm = "".join(f"\\cmidrule(lr){{{2 + 4 * j}-{5 + 4 * j}}}" for j in range(3))
        sub = " & ".join(["Upper & $\\pm$1 pp & Margin & Det."] * 3)
        L = ["\\begin{tabular}{l" + "rrrr" * 3 + "}", "\\toprule", f" & {head} \\\\", cm, f"Meta-task & {sub} \\\\",
             "\\midrule"]
        for t, lab in TASKS:
            cells = []
            for k in (1, 10, 30):
                e = E.loc[(t, k)]
                cells += [f"{e.max_hi:.1f}", f"{int(e.equiv1)}", f"${pp(e.margin / 100)}$",
                          f"{e.mde:.1f}"]
            L.append(f"{lab} & " + " & ".join(cells) + " \\\\")
        L += ["\\bottomrule", "\\end{tabular}"]
        (out / "equiv.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


def bo_table(src, out):
    """Supplementary: bo.tex, the warm-start of a real Bayesian optimizer on HPO (bo_warmstart.py). First row: value
    of random sources after t evaluations; then the gain of each condition over random sources, in pp, bold when Holm
    p < 0.05 against the 200 random representations and above them."""
    f = src / "bo_HPO.csv"
    if not f.exists():
        return
    D = pd.read_csv(f)
    ts = sorted(D.t.unique())
    get = lambda c, t: D[(D.condition == c) & (D.t == t)].iloc[0]
    L = ["\\begin{tabular}{l" + "r" * len(ts) + "}", "\\toprule",
         "Condition & " + " & ".join(f"$t{{=}}{t}$" for t in ts) + " \\\\", "\\midrule",
         "\\textit{Random sources (value)} & " + " & ".join(f"{get('Random sources', t).value:.1f}" for t in ts) + " \\\\",
         "\\midrule"]
    rows = [("Oracle", "Oracle (true performance)"), ("Constant", "Constant (best on average)"),
            ("Random representations (mean)", "Random representations (mean)"), ("Cold start", "Cold start")]
    for c, lab in rows:
        L.append(f"{lab} & " + " & ".join(f"${pp(get(c, t).gain / 100)}$" for t in ts) + " \\\\")
    L.append("\\midrule")
    for rep, lab in ROWS:
        cells = []
        for t in ts:
            r = get(rep, t)
            v = pp(r.gain / 100)
            cells.append(f"{{\\boldmath${v}$}}" if bool(r.above) else f"${v}$")
        L.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (out / "bo.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


def curve_table(src, out):
    """Supplementary: curve.tex, the training-size curve (curva_fontes.py). TRIO, MetaBu and the encoder of Zajko and
    Woznica retrained on 25-100% of the training datasets: gain over random neighbors at k = 1 and 10, in pp, and
    the alignment, per meta-task."""
    f = src / "curva_fontes.csv"
    if not f.exists():
        return
    D = pd.read_csv(f)
    pcts = sorted(D.pct.unique())
    lab = dict(ROWS)
    tasks = [(t, l) for t, l in TASKS if t in set(D.task)]
    n = len(pcts)
    L = ["\\begin{tabular}{ll" + "r" * (3 * n) + "}", "\\toprule",
         f" & & \\multicolumn{{{n}}}{{c}}{{Gain, $k=1$}} & \\multicolumn{{{n}}}{{c}}{{Gain, $k=10$}}"
         f" & \\multicolumn{{{n}}}{{c}}{{Alignment}} \\\\",
         f"\\cmidrule(lr){{3-{2 + n}}}\\cmidrule(lr){{{3 + n}-{2 + 2 * n}}}\\cmidrule(lr){{{3 + 2 * n}-{2 + 3 * n}}}",
         "Meta-task & Representation & " + " & ".join([f"{p}\\%" for p in pcts] * 3) + " \\\\", "\\midrule"]
    for i, (t, tl) in enumerate(tasks):
        if i:
            L.append("\\midrule")
        reps = list(dict.fromkeys(D[D.task == t].rep))
        for j, rep in enumerate(reps):
            R = D[(D.task == t) & (D.rep == rep)].set_index("pct")
            cells = [f"${pp(R.d1[p] / 100)}$" for p in pcts] + [f"${pp(R.d10[p] / 100)}$" for p in pcts] \
                + [f"{R.ali[p] + 0.0 if round(R.ali[p], 2) else 0.0:.2f}" for p in pcts]
            L.append(f"{tl if j == 0 else ''} & {lab.get(rep, rep)} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (out / "curve.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


def hpob_table(src, out):
    """Supplementary: the gain table on the three search spaces of HPO-B (random_baselines.py --tasks HPOB...)."""
    if not all((src / f"summary_{t}.csv").exists() for t, _ in HPOB):
        return
    S = {t: pd.read_csv(src / f"summary_{t}.csv").set_index("rep") for t, _ in HPOB}
    (out / "hpob.tex").write_text("\n".join(gain_table(S, HPOB, consts(src, "_HPOB"), mark=False)) + "\n", encoding="utf-8")


def ablation_table(src, out):
    """Supplementary: target ablation (target_ablation.py). Gain over random neighbors, in points, of the k-NN with the
    real target vector and with three queries that ignore the target, mean over the compared representations, and the
    share of the 1-NN picks of the uniform query that fall on the ten most picked sources (central sources, the hubs of
    the literature on nearest neighbors)."""
    if not all((src / f"target_ablation_{t}.csv").exists() for t, _ in TASKS):
        return
    reps = [r for r, _ in ROWS]
    K = ("1", "10", "30")
    modes = [("real", "Real"), ("uniform", "Unif."), ("permuted", "Other"), ("gaussian", "Gauss.")]
    head = " & ".join(f"\\multicolumn{{{len(modes)}}}{{c}}{{$k{{=}}{k}$}}" for k in K)
    cm = "".join(f"\\cmidrule(lr){{{3 + len(modes) * j}-{2 + len(modes) * (j + 1)}}}" for j in range(len(K)))
    sub = " & ".join([" & ".join(lab for _, lab in modes)] * len(K))
    A = ["\\begin{tabular}{lr" + "rrrr" * len(K) + "}", "\\toprule", f" & & {head} \\\\", cm,
         f"Meta-task & Top 10 & {sub} \\\\", "\\midrule"]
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
        cells = [cell(r, f"d{k}", f"p{k}", sig=rep != "Oracle") for k in ("1", "10", "30")]
        cells.append(num(r, "ali", None if rep in NOTEST else "p_ali"))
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
    # the controls of Table II (robust_ctrl_<TASK>.csv), below a rule as in that table
    C = {t: pd.read_csv(src / f"robust_ctrl_{t}.csv").set_index("rep") for t, _ in TASKS
         if (src / f"robust_ctrl_{t}.csv").exists()}
    if len(C) == len(TASKS):
        B.append("\\midrule")
        for rep, lab in [("Random", "Random representation"), ("Constant", "Constant (best on average)"),
                         ("Oracle", "Oracle (true performance)")]:
            cells = [f"${100 * C[t].loc[rep, 'd1']:+.1f}$ [{100 * C[t].loc[rep, 'd1_lo']:+.1f}, "
                     f"{100 * C[t].loc[rep, 'd1_hi']:+.1f}]" if rep in C[t].index else "--" for t, _ in TASKS]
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
