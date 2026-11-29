"""Why is random hard to beat? Experiments of the IJCNN paper on three meta-tasks (HPO, IR, PIPES).

The script reuses the loading, folds, normalization and scoring of the unified evaluation of the long version
(src/experiments/analysis/evaluate_metatask.py in the ICML-2027 repository) with the same arguments as
src/experiments/queues/run_unified_eval.sh, so every value matches the published 1-NN results. It adds:

  E1  k-NN for k in K against random neighbors with the same k (exact expectation for k = 1, DRAWS draws otherwise).
      Test: is the mean value over targets higher than that of a random representation? The null distribution comes
      from NULL_REPS random representations (32 dimensions from U(-1, 1)) evaluated exactly like the real ones, so it
      keeps the dependence between targets that one fixed embedding creates; two-sided Monte Carlo p, Holm over the
      representations, at k = 1, 11 and 30. A Wilcoxon test over targets is not used here: the value of a random set
      is skewed and often tied, and the targets of one embedding are not independent, so it flags even the random
      representation. We also report d, the mean difference from random neighbors, and the mean percentile of the
      value among the random sets (0 = above every random set, 50 = a typical one, mid-ranks for ties);
  E2  at k = 1 that percentile is the rank of the chosen source among all sources of the target;
  E3  alignment of each representation with performance: per target, minus the Spearman correlation between the
      distance to every source and the value of that source's best configuration on the target (0 for a random
      representation, positive when nearer sources are better), averaged over targets and tested against the same
      null distribution of random representations, Holm;
  E4  random forest on each representation against the random forest on the random representation (per-target values
      of the unified evaluation, eval_<NAME>_all_targets.csv), Wilcoxon and Holm;
  plus the oracle q: the true targets of FAST (share of each component value among the b best configurations of a
  dataset), used as a representation. It sees the row of the target and is a reference, not a method.

Usage (from any folder):
  python random_baselines.py --icml-root "<path to ICML 2027>" --out resultados
Outputs: resultados/summary_<TASK>.csv (one row per representation), resultados/kcurve_<TASK>.csv (mean value per k)
and resultados/random_baselines.txt (readable summary).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

K_LIST = [1, 3, 5, 7, 11, 15, 21, 30, 45, 60]
K_TEST = [1, 11, 30]
DRAWS = 200        # random neighbor sets per target and k (expected value and percentile)
NULL_REPS = 1000   # random representations of the null distribution of the tests
REPS = "PyMFE ECoL D2V TabPFN MetaBu Dida TRIO Zajko AutoIRAD Maldonado liltab ClustRecNet TabMF Random FAST".split()
FR = "src/experiments/fast/results"
TASKS = {   # name: (folder, evaluator options as in run_unified_eval.sh, b of FAST)
    "HPO": ("meta-tasks/hpo", dict(splits="meta-tasks/hpo/data/splits.csv", response="Y_valid", normalized=True,
                                    fold_dirs=[], raw=False), 20),
    "IR": ("meta-tasks/imbalanced_regression", dict(splits=None, response="Y", normalized=False,
                                                    fold_dirs=[f"{FR}/ir_kfold"], raw=True), 1),
    "METAML": ("meta-tasks/metaml", dict(splits=None, response="Y", normalized=False,
                                         fold_dirs=[f"{FR}/metaml", f"{FR}/metaml_baselines/pipes"], raw=False), 1),
    # NN vs. GBDT (McElfresh et al., 2023): algorithm selection among 16 algorithms; datasets that ECoL cannot embed
    # within the time limit leave the evaluation for every representation (--drop-missing ECoL)
    "TABZILLA": ("meta-tasks/tabzilla", dict(splits=None, response="Y", normalized=False, drop=["ECoL"],
                                             fold_dirs=[f"{FR}/tabzilla", f"{FR}/tabzilla_baselines/pipes"],
                                             raw=False), 1),
    "PIPES": ("meta-tasks/pipes", dict(splits=None, response="Y", normalized=False, fold_dirs=[f"{FR}/pipes"],
                                       raw=False), 10),
}
DEFAULT_TASKS = ["HPO", "TABZILLA", "METAML"]   # one per type: optimization, algorithm selection, pipelines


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
    """Share of each value of each component among the b best configurations of every dataset (target of FAST)."""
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
    grid = pd.read_csv(task / "data" / "config_grid.csv")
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
    Y = f[opt["response"]].astype(float)[keep]
    if opt["normalized"]:
        Y = EM.norm_rows(Y)
    Yv = Y
    Yn = Y.copy() if opt["raw"] else EM.norm_rows(Y)
    n = len(names)
    allidx = np.arange(n)
    best_of = [np.flatnonzero(np.isclose(Yn[j], Yn[j].max())) for j in range(n)]
    src = np.array([[Yv[i, best_of[j]].mean() for j in range(n)] for i in range(n)])
    reps["Oracle q"] = [EM.scale_cols(oracle_q(EM.norm_rows(Y), grid, b))] * EM.N_FOLDS
    test_fold = np.empty(n, int)
    for k, (_, test, _, _) in enumerate(fl):
        test_fold[test] = k
    # random neighbors: exact for k = 1 (all sources), DRAWS draws otherwise; oracle neighbors for reference
    rnd, dist = {}, {}
    for k in K_LIST:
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
        vk, ali = eval_rep(Zs, K_LIST)
        pk = {k: np.array([pctl(vk[k][i], dist[k][i]) for i in allidx]) for k in K_TEST}
        res[rep] = (vk, pk, ali)
    # tests over the representations (the oracle q is a reference and stays out of the Holm family)
    fam = [r for r in res if r != "Oracle q"]
    rows = {r: dict(rep=r) for r in res}
    for k in K_TEST:
        ps = [p_null(res[r][0][k].mean(), null_v[k]) for r in fam]
        for r, p in zip(fam, holm(ps)):
            rows[r].update({f"v{k}": res[r][0][k].mean(), f"d{k}": (res[r][0][k] - rnd[k]).mean(),
                            f"pct{k}": res[r][1][k].mean(), f"p{k}": p})
        q = res["Oracle q"]
        rows["Oracle q"].update({f"v{k}": q[0][k].mean(), f"d{k}": (q[0][k] - rnd[k]).mean(),
                                 f"pct{k}": q[1][k].mean(), f"p{k}": p_null(q[0][k].mean(), null_v[k])})
        rows["Random"].update({f"null_mean{k}": null_v[k].mean(), f"null_sd{k}": null_v[k].std(),
                               f"null_lo{k}": np.quantile(null_v[k], 0.025), f"null_hi{k}": np.quantile(null_v[k], 0.975)})
    ps = [p_null(np.nanmean(res[r][2]), null_a) for r in fam]
    for r, p in zip(fam, holm(ps)):
        rows[r].update(ali=np.nanmean(res[r][2]), p_ali=p)
    rows["Oracle q"].update(ali=np.nanmean(res["Oracle q"][2]), p_ali=p_null(np.nanmean(res["Oracle q"][2]), null_a))
    # E4: random forest against the random forest on the random representation (unified per-target values)
    tf = task / "results" / f"eval_{name}_all_targets.csv"
    check = {}
    if tf.exists():
        T = pd.read_csv(tf)
        base = T["Random|RF"].to_numpy()
        rf_reps = [r for r in fam if r != "Random" and f"{r}|RF" in T]
        ps = [wil(T[f"{r}|RF"].to_numpy() - base) for r in rf_reps]
        for r, p in zip(rf_reps, holm(ps)):
            rows[r].update(dict(rf=T[f"{r}|RF"].mean(), rf_random=base.mean(), d_rf=(T[f"{r}|RF"] - base).mean(), p_rf=p))
        for r in fam:   # the 1-NN of this script must match the unified evaluation
            if f"{r}|1-NN" in T:
                check[r] = float(np.abs(T[f"{r}|1-NN"].to_numpy() - res[r][0][1]).max())
    summ = pd.DataFrame(rows.values())
    curve = pd.DataFrame({"k": K_LIST, "random_neighbors": [rnd[k].mean() for k in K_LIST],
                          **{r: [res[r][0][k].mean() for k in K_LIST] for r in res}})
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
    lines = []
    for name in a.tasks:
        folder, opt, b = TASKS[name]
        summ, curve, meta = run_task(EM, root, name, folder, opt, b, np.random.default_rng(0))
        summ.to_csv(out / f"summary_{name}.csv", index=False)
        curve.to_csv(out / f"kcurve_{name}.csv", index=False)
        lines.append(f"== {name}  n={meta['n']}  random(1)={meta['random1']:.4f}  oracle(1)={meta['oracle1']:.4f}")
        if meta["missing"]:
            lines.append(f"   missing representations: {', '.join(meta['missing'])}")
        lines.append("   max |1-NN here - unified| per representation: "
                     + ", ".join(f"{r} {v:.1e}" for r, v in meta["check"].items()))
        cols = ["rep"] + [c for k in K_TEST for c in (f"d{k}", f"pct{k}", f"p{k}")] + ["ali", "p_ali", "d_rf", "p_rf"]
        lines.append(summ.reindex(columns=cols).to_string(index=False, float_format=lambda x: f"{x:.4g}"))
        lines.append("   k-curve (mean value):")
        lines.append(curve.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        lines.append("")
        print("\n".join(lines[-6:]), flush=True)
    (out / "random_baselines.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
