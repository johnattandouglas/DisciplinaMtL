"""Why is random hard to beat? Experiments of the IJCNN paper on three meta-tasks, one per use of meta-learning:
HPO (optimization), NN vs. GBDT (TABZILLA, algorithm selection) and MetaML (pipeline recommendation).

Representations (REPS): the five learned for meta-learning in the scoping review whose input does not depend on the
order of rows and columns (Dataset2Vec, TRIO, MetaBu, liltab, Zajko and Woznica; MetaBu was added to the review by
expert knowledge and back to the experiments on 07/12/2026), and PyMFE (hand-crafted) as the reference. MetaBu needs
a distribution of good configurations and has no representation on MetaML, whose labels are one-hot.

The script reuses the loading, folds, normalization and scoring of the unified evaluation of the benchmark
(src/experiments/analysis/evaluate_metatask.py in the ICML-2027 repository, which holds the meta-tasks and the
representations) with the same arguments as src/experiments/queues/run_unified_eval.sh, so every 1-NN value matches
that evaluation. It adds:

  E1  k-NN for k in K against random neighbors with the same k (exact expectation for k = 1, DRAWS draws otherwise).
      Test: is the mean value over targets higher than that of a random representation? The null distribution comes
      from NULL_REPS random representations (32 dimensions from U(-1, 1)) evaluated exactly like the real ones, so it
      keeps the dependence between targets that one fixed embedding creates; two-sided Monte Carlo p, Holm over the
      representations, at k = 1, 10 and 30. A Wilcoxon test over targets is not used here: the value of a random set
      is skewed and often tied, and the targets of one embedding are not independent, so it flags even the random
      representation. We also report d, the mean difference from random neighbors, and the mean percentile of the
      value among the random sets (0 = above every random set, 50 = a typical one, mid-ranks for ties);
  E2  at k = 1 that percentile is the rank of the chosen source among all sources of the target;
  E3  alignment of each representation with performance: per target, minus the Spearman correlation between the
      distance to every source and the value of that source's best configuration on the target (0 for a random
      representation, positive when nearer sources are better), averaged over targets and tested against the same
      null distribution of random representations, Holm;
  E4  does a representation that learns from past results fit the datasets it was trained on without generalizing?
      Alignment as in E3 with the training datasets of the fold as sources, for training targets (in-sample) and test
      targets; per dataset, the mean over the folds in which it trains minus the fold in which it is tested; paired
      Wilcoxon over datasets, Holm. Representations that see no performance (PyMFE) are the sanity check;
  plus the oracle: each dataset represented by the share of each component value among its b best configurations,
  computed from its own row of Y (b = 20 on HPO, whose 3,456 configurations have many near-ties at the top, and 1
  elsewhere). It sees the row of the target and is a reference, not a method.

Usage (from any folder):
  python random_baselines.py --icml-root "<path to ICML 2027>" --out resultados
Outputs: resultados/summary_<TASK>.csv (one row per representation), resultados/kcurve_<TASK>.csv (mean value per k)
resultados/random_baselines_<TASK>.txt and resultados/random_baselines.txt (readable summaries).
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

K_LIST = [1] + list(range(5, 61, 5))   # regular grid: the k-NN averages the neighbors (no vote), so k need not be odd
K_TEST = [1, 10, 30]
DRAWS = 200        # random neighbor sets per target and k (expected value and percentile)
NULL_REPS = 1000   # random representations of the null distribution of the tests
REPS = "PyMFE D2V TRIO MetaBu liltab Zajko Random".split()
FR = "src/experiments/fast/results"
TASKS = {   # name: (folder, evaluator options as in run_unified_eval.sh, b of the oracle)
    "HPO": ("meta-tasks/hpo", dict(splits="meta-tasks/hpo/data/splits.csv", response="Y_valid", normalized=True,
                                    fold_dirs=[], raw=False), 20),
    "IR": ("meta-tasks/imbalanced_regression", dict(splits=None, response="Y", normalized=False,
                                                    fold_dirs=[f"{FR}/ir_kfold"], raw=True), 1),
    "METAML": ("meta-tasks/metaml", dict(splits=None, response="Y", normalized=False,
                                         fold_dirs=[f"{FR}/metaml", f"{FR}/metaml_baselines/pipes"], raw=False), 1),
    # NN vs. GBDT (McElfresh et al., 2023): algorithm selection among 16 algorithms on 118 OpenML datasets (the unified
    # evaluation runs it with --drop-missing ECoL, which drops no dataset because ECoL was not extracted here)
    "TABZILLA": ("meta-tasks/tabzilla", dict(splits=None, response="Y", normalized=False, drop=["ECoL"],
                                             fold_dirs=[f"{FR}/tabzilla", f"{FR}/tabzilla_baselines/pipes"],
                                             raw=False), 1),
    "PIPES": ("meta-tasks/pipes", dict(splits=None, response="Y", normalized=False, fold_dirs=[f"{FR}/pipes"],
                                       raw=False), 10),
    # Meta-Scaler (de Amorim et al., TNNLS 2025): selection of the scaling technique, the agg:Scaler view of the
    # SCALING meta-task (mean accuracy of each of 6 scaling techniques over 12 classifiers, 382 datasets)
    "SCALING": ("meta-tasks/scaling_techniques", dict(splits=None, response="Y", normalized=False, view="agg:Scaler",
                                                      fold_dirs=[f"{FR}/scaling", f"{FR}/scaling_baselines/pipes"],
                                                      raw=False), 1),
    # HPO-B (Pineda Arango et al., 2021): three search spaces on the 54 datasets of the benchmark, 1,000 configurations
    # each, with the options of run_unified_eval.sh (asked by the simulated review, 06/12/2026; supplementary only)
    # config_grid.csv stacks the three spaces, so space keeps the rows of one; its continuous hyperparameters are cut
    # into quintiles for the oracle, which then counts these bins among the b = 20 best configurations, as on HPO
    **{f"HPOB{s}": ("meta-tasks/hpo_b", dict(splits=None, response=f"Y_{s}", normalized=False, drop=["ECoL"],
                                              fold_dirs=[f"{FR}/hpob{s}", f"{FR}/hpob{s}_baselines/pipes"],
                                              raw=False, space=s), 20)
       for s in (5527, 5965, 5971)},
}
# optimization, algorithm selection, and pipelines (classification, imbalanced regression, scaling technique)
DEFAULT_TASKS = ["HPO", "TABZILLA", "PIPES", "IR", "SCALING"]   # MetaML (0/1 score) moved to the supplementary (author, 03/12/2026)


def load_grid(task, opt):
    """config_grid.csv of a meta-task; on HPO-B, the rows of one search space, its active hyperparameters only, with
    the continuous ones cut into quintiles."""
    grid = pd.read_csv(task / "data" / "config_grid.csv")
    if "space" in opt:
        grid = grid[grid.Space == opt["space"]].drop(columns=["Space", "Config"]).dropna(axis=1, how="all")
        grid = grid.reset_index(drop=True).apply(lambda c: pd.qcut(c, 5, duplicates="drop") if c.nunique() > 10 else c)
        grid = grid.astype(object).map(str)
    return grid


def task_matrix(EM, f, grid, opt):
    """Performance matrix of a meta-task and its configuration grid, after the view of the unified evaluation
    (all, where:<col>=<value> or agg:<col>)."""
    view = opt.get("view", "all")
    Y = EM.make_view(f[opt["response"]].astype(float), grid, view)
    if view.startswith("agg:"):
        col = view[4:]
        grid = pd.DataFrame({col: sorted(grid[col].astype(str).unique())})
    elif view.startswith("where:"):
        col, val = view[6:].split("=")
        grid = grid[grid[col].astype(str) == val].drop(columns=[col]).reset_index(drop=True)
    return Y, grid


def view_tag(opt):
    return re.sub(r"[^A-Za-z0-9]+", "_", opt.get("view", "all")).strip("_")


def holm(ps):
    from statsmodels.stats.multitest import multipletests
    ps = np.asarray(ps, float)
    out = np.full_like(ps, np.nan)
    ok = ~np.isnan(ps)
    if ok.any():
        out[ok] = multipletests(ps[ok], method="holm")[1]
    return out


def wil(d):
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    if len(d) == 0 or np.allclose(d, 0):
        return 1.0
    return wilcoxon(d, zero_method="wilcox").pvalue


def oracle_q(Yn, grid, b):
    """Share of each value of each component among the b best configurations of every dataset (the oracle)."""
    cols = []
    for c in grid.columns:
        g = grid[c].astype(str).to_numpy()
        vals = sorted(set(g))
        top = np.argsort(-Yn, axis=1, kind="stable")[:, :b]
        cols.append(np.stack([(g[top] == v).mean(axis=1) for v in vals], axis=1))
    return np.hstack(cols)


def run_task(EM, root, name, folder, opt, b, rng):
    task = root / folder
    f = np.load(task / "data" / "meta_task.npz", allow_pickle=False)
    names = [str(x) for x in f["names"]]
    Yall, grid = task_matrix(EM, f, load_grid(task, opt), opt)
    assert Yall.shape[1] == len(grid), (Yall.shape, grid.shape)
    fl = EM.splits_folds(root / opt["splits"], names) if opt["splits"] else EM.folds(len(names))
    EM.DROP_MISSING.clear()
    EM.MISSING.clear()
    EM.DROP_MISSING.update(opt.get("drop", []))
    reps = EM.load_reps(task, names, [root / d for d in opt["fold_dirs"]], fl)
    keep = np.array([x not in EM.MISSING for x in names])
    if not keep.all():
        names, fl, reps = EM.drop_datasets(keep, names, fl, reps)
    reps = {r: reps[r] for r in REPS if r in reps}
    missing = [r for r in REPS if r not in reps]
    Y = Yall[keep]
    if opt["normalized"]:
        Y = EM.norm_rows(Y)
    Yv = Y
    Yn = Y.copy() if opt["raw"] else EM.norm_rows(Y)
    n = len(names)
    K = [k for k in K_LIST if k < n]   # every k of the grid on the five meta-tasks of the paper; up to 50 on HPO-B (54 datasets)
    allidx = np.arange(n)
    best_of = [np.flatnonzero(np.isclose(Yn[j], Yn[j].max())) for j in range(n)]
    src = np.array([[Yv[i, best_of[j]].mean() for j in range(n)] for i in range(n)])
    reps["Oracle"] = [EM.scale_cols(oracle_q(EM.norm_rows(Y), grid, b))] * EM.N_FOLDS
    test_fold = np.empty(n, int)
    for k, (_, test, _, _) in enumerate(fl):
        test_fold[test] = k
    # random neighbors: exact for k = 1 (all sources), DRAWS draws otherwise; oracle neighbors for reference
    rnd, dist = {}, {}
    for k in K:
        if k == 1:
            dist[k] = [src[i, np.delete(allidx, i)] for i in allidx]
        else:
            dist[k] = [np.array([EM.value(Yv[i], Yn[rng.choice(np.delete(allidx, i), k, replace=False)].mean(axis=0))
                                 for _ in range(DRAWS)]) for i in allidx]
        rnd[k] = np.array([x.mean() for x in dist[k]])

    def pctl(v, ref):   # percentile of v within the random distribution ref (0 = above all, 50 = typical)
        return 100 * ((ref > v + 1e-12).sum() + 0.5 * np.isclose(ref, v).sum()) / len(ref)

    def eval_rep(Zs, ks):
        """k-NN value of every target for k in ks, and the alignment of the representation with performance."""
        vk = {k: np.empty(n) for k in ks}
        ali = np.empty(n)
        for i in allidx:
            Z = Zs[test_fold[i]]
            o = np.delete(allidx, i)
            d = np.linalg.norm(Z[o] - Z[i], axis=1)
            order = o[np.argsort(d, kind="stable")]
            for k in ks:
                vk[k][i] = EM.value(Yv[i], Yn[order[:k]].mean(axis=0))
            so = src[i, o]
            ali[i] = -spearmanr(d, so).statistic if np.ptp(so) > 0 and np.ptp(d) > 0 else np.nan
        return vk, ali

    # null distribution: NULL_REPS random representations (32 dimensions from U(-1, 1)), evaluated exactly like the
    # real ones, so the test keeps the dependence between targets that one fixed embedding creates
    null_v = {k: np.empty(NULL_REPS) for k in K_TEST}
    null_a = np.empty(NULL_REPS)
    for r in range(NULL_REPS):
        Zr = EM.scale_cols(rng.uniform(-1, 1, size=(n, 32)))
        vk, ali = eval_rep([Zr] * EM.N_FOLDS, K_TEST)
        for k in K_TEST:
            null_v[k][r] = vk[k].mean()
        null_a[r] = np.nanmean(ali)

    def p_null(obs, null):   # two-sided Monte Carlo p around the centre of the null distribution
        c = null.mean()
        return (1 + np.sum(np.abs(null - c) >= abs(obs - c) - 1e-15)) / (len(null) + 1)

    orc = np.array([src[i, np.delete(allidx, i)].max() for i in allidx])
    res = {}
    for rep, Zs in reps.items():
        vk, ali = eval_rep(Zs, K)
        pk = {k: np.array([pctl(vk[k][i], dist[k][i]) for i in allidx]) for k in K_TEST}
        res[rep] = (vk, pk, ali)
    # tests over the compared representations; the random representation and the oracle are controls, stay out of
    # the Holm family and get an uncorrected p (the random representation must not differ from the null)
    CTRL = ("Oracle", "Random")
    fam = [r for r in res if r not in CTRL]
    rows = {r: dict(rep=r) for r in res}
    for k in K_TEST:
        ps = [p_null(res[r][0][k].mean(), null_v[k]) for r in fam]
        for r, p in zip(fam, holm(ps)):
            rows[r].update({f"v{k}": res[r][0][k].mean(), f"d{k}": (res[r][0][k] - rnd[k]).mean(),
                            f"pct{k}": res[r][1][k].mean(), f"p{k}": p})
        for c in CTRL:
            q = res[c]
            rows[c].update({f"v{k}": q[0][k].mean(), f"d{k}": (q[0][k] - rnd[k]).mean(),
                            f"pct{k}": q[1][k].mean(), f"p{k}": p_null(q[0][k].mean(), null_v[k])})
        rows["Random"].update({f"null_mean{k}": null_v[k].mean(), f"null_sd{k}": null_v[k].std(),
                               f"null_lo{k}": np.quantile(null_v[k], 0.025), f"null_hi{k}": np.quantile(null_v[k], 0.975)})
    ps = [p_null(np.nanmean(res[r][2]), null_a) for r in fam]
    for r, p in zip(fam, holm(ps)):
        rows[r].update(ali=np.nanmean(res[r][2]), p_ali=p)
    for c in CTRL:
        rows[c].update(ali=np.nanmean(res[c][2]), p_ali=p_null(np.nanmean(res[c][2]), null_a))
    # reproduction check: the 1-NN of this script must match the per-target values of the unified evaluation
    tf = task / "results" / f"eval_{name}_{view_tag(opt)}_targets.csv"
    check = {}
    if tf.exists():
        T = pd.read_csv(tf)
        for r in fam + ["Random"]:
            if f"{r}|1-NN" in T:
                check[r] = float(np.abs(T[f"{r}|1-NN"].to_numpy() - res[r][0][1]).max())
    # E4: alignment on the training datasets of a fold (in-sample) against its test datasets, with the training
    # datasets as sources in both cases; per dataset, the mean over the folds in which it trains minus the fold in
    # which it is tested, paired Wilcoxon over datasets, Holm over the compared representations
    def ali_src(Z, i, pool):
        o = pool[pool != i]
        d = np.linalg.norm(Z[o] - Z[i], axis=1)
        s = src[i, o]
        return -spearmanr(d, s).statistic if np.ptp(s) > 0 and np.ptp(d) > 0 else np.nan

    gaps = {}
    for r in fam + ["Random"]:
        a_in, a_out = [[] for _ in range(n)], [[] for _ in range(n)]
        for k, (_, test, train, _) in enumerate(fl):
            for i in train:
                a_in[i].append(ali_src(reps[r][k], i, train))
            for i in test:
                a_out[i].append(ali_src(reps[r][k], i, train))
        ain = np.array([np.nanmean(x) if len(x) else np.nan for x in a_in])
        aout = np.array([np.nanmean(x) if len(x) else np.nan for x in a_out])
        ok = ~np.isnan(ain) & ~np.isnan(aout)
        gaps[r] = (ain[ok], aout[ok])
    ps = [wil(gaps[r][0] - gaps[r][1]) for r in fam]
    for r, p in zip(fam, holm(ps)):
        rows[r].update(ali_in=gaps[r][0].mean(), ali_out=gaps[r][1].mean(), p_gap=p)
    rows["Random"].update(ali_in=gaps["Random"][0].mean(), ali_out=gaps["Random"][1].mean(),
                          p_gap=wil(gaps["Random"][0] - gaps["Random"][1]))
    summ = pd.DataFrame(rows.values())
    curve = pd.DataFrame({"k": K, "random_neighbors": [rnd[k].mean() for k in K],
                          **{r: [res[r][0][k].mean() for k in K] for r in res}})
    meta = dict(n=n, oracle1=orc.mean(), random1=rnd[1].mean(), missing=missing, check=check)
    return summ, curve, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--icml-root", required=True, type=Path)
    ap.add_argument("--out", default="resultados", type=Path)
    ap.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS, choices=list(TASKS))
    a = ap.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    root = a.icml_root.resolve()
    sys.path.insert(0, str(root / "src" / "experiments" / "analysis"))
    os.chdir(root)
    import evaluate_metatask as EM
    for name in a.tasks:
        lines = []
        folder, opt, b = TASKS[name]
        summ, curve, meta = run_task(EM, root, name, folder, opt, b, np.random.default_rng(0))
        summ.to_csv(out / f"summary_{name}.csv", index=False)
        curve.to_csv(out / f"kcurve_{name}.csv", index=False)
        lines.append(f"== {name}  n={meta['n']}  random(1)={meta['random1']:.4f}  oracle(1)={meta['oracle1']:.4f}")
        if meta["missing"]:
            lines.append(f"   missing representations: {', '.join(meta['missing'])}")
        lines.append("   max |1-NN here - unified| per representation: "
                     + ", ".join(f"{r} {v:.1e}" for r, v in meta["check"].items()))
        cols = ["rep"] + [c for k in K_TEST for c in (f"d{k}", f"pct{k}", f"p{k}")] + ["ali", "p_ali", "ali_in", "ali_out", "p_gap"]
        lines.append(summ.reindex(columns=cols).to_string(index=False, float_format=lambda x: f"{x:.4g}"))
        lines.append("   k-curve (mean value):")
        lines.append(curve.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        lines.append("")
        print("\n".join(lines[:3]), flush=True)
        (out / f"random_baselines_{name}.txt").write_text("\n".join(lines), encoding="utf-8")
    # readable summary of every task run so far, in the order of DEFAULT_TASKS
    parts = [out / f"random_baselines_{t}.txt" for t in DEFAULT_TASKS]
    (out / "random_baselines.txt").write_text("\n".join(p.read_text(encoding="utf-8") for p in parts if p.exists()),
                                              encoding="utf-8")


if __name__ == "__main__":
    main()
