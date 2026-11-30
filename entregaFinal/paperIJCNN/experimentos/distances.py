"""Does the distance metric change the k-NN? Experiment E5 of the IJCNN paper.

For every meta-task, representation and distance, the k-NN of random_baselines.py is rerun with the distance replaced:
  Euclidean (L2, the default), Manhattan (L1), Chebyshev (L-infinity), fractional Minkowski (p = 0.5, proposed for
  high dimensions), cosine, Mahalanobis (Ledoit-Wolf covariance of the training datasets of the fold), and Hamming and
  Jaccard on the embedding binarized at the median of each dimension over the training datasets of the fold (both are
  defined for binary or set data, so a real-valued embedding must be binarized first).
Every embedding is min-max scaled per column first, as in the main experiment. Ties are broken by index, as in the main
experiment, except for the discrete Hamming and Jaccard distances, whose frequent ties are broken at random.

Outputs, per task (resultados/distances_<TASK>.csv), one row per representation and distance:
  v{k}, d{k}  value of the k-NN and gain over random neighbors with the same k (k = 1, 11, 30);
  p{k}        two-sided Monte Carlo p against NULL_REPS random representations under the same distance, Holm over the
              representations within a distance;
  ali         alignment with performance (minus the Spearman correlation between distance and source value);
  chg1        share of targets whose nearest source differs from the Euclidean one;
and per representation and k the Friedman test over targets of the values under the eight distances (p_dist{k}, Holm
over the representations), which asks whether the distance changes the value at all.
The Euclidean rows reproduce the values of random_baselines.py exactly (checked at the end).
Usage: python distances.py --icml-root "<path to ICML 2027>" --task HPO --out resultados
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import friedmanchisquare, rankdata
from sklearn.covariance import LedoitWolf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import random_baselines as RB  # noqa: E402

K_TEST = [1, 11, 30]
NULL_REPS = 500
DISTS = ["Euclidean", "Manhattan", "Chebyshev", "Minkowski-0.5", "Cosine", "Mahalanobis", "Hamming", "Jaccard"]


def dist_matrix(Z, train, name):
    """Pairwise distances between all datasets under one metric; statistics (covariance, medians) from `train`."""
    if name == "Euclidean":
        return cdist(Z, Z)
    if name == "Manhattan":
        return cdist(Z, Z, "cityblock")
    if name == "Chebyshev":
        return cdist(Z, Z, "chebyshev")
    if name == "Minkowski-0.5":
        return np.stack([(np.abs(Z - z) ** 0.5).sum(axis=1) ** 2 for z in Z])
    if name == "Cosine":
        Zc = Z + 1e-12   # an all-zero row (constant columns) would have no direction
        return cdist(Zc, Zc, "cosine")
    if name == "Mahalanobis":   # Euclidean distance after whitening by the Cholesky factor of the precision matrix
        keep = np.ptp(Z[train], axis=0) > 0
        Zk = Z[:, keep]
        P = LedoitWolf().fit(Zk[train]).precision_
        W = Zk @ np.linalg.cholesky((P + P.T) / 2)
        return cdist(W, W)
    B = Z > np.median(Z[train], axis=0)
    return cdist(B, B, "hamming" if name == "Hamming" else "jaccard")


def knn_values(D, idx, Yv, Yn, ks):
    """k-NN value of the targets idx (rows of D) for k in ks: best configuration of the mean normalized row of the k
    nearest other datasets, ties broken in expectation (as EM.value)."""
    Dt = D[idx].copy()
    Dt[np.arange(len(idx)), idx] = np.inf
    order = np.argsort(Dt, axis=1, kind="stable")
    out = {}
    for k in ks:
        M = Yn[order[:, :k]].mean(axis=1)
        best = np.isclose(M, M.max(axis=1, keepdims=True))
        out[k] = (Yv[idx] * best).sum(axis=1) / best.sum(axis=1)
    return out, order[:, 0]


def alignment(D, idx, src):
    n = D.shape[0]
    a = np.full(len(idx), np.nan)
    for j, i in enumerate(idx):
        o = np.delete(np.arange(n), i)
        d, s = D[i, o], src[i, o]
        if np.ptp(d) > 0 and np.ptp(s) > 0:
            a[j] = -np.corrcoef(rankdata(d), rankdata(s))[0, 1]
    return a


def per_target(Zs, fl, test_fold, name, Yv, Yn, src, rng, ks, with_ali=True):
    """Values, nearest source and alignment of every target, each embedded by the extractor of its test fold."""
    n = len(test_fold)
    vals = {k: np.empty(n) for k in ks}
    nn = np.empty(n, int)
    ali = np.full(n, np.nan)
    for f, (_, test, train, _) in enumerate(fl):
        D = dist_matrix(Zs[f], train, name)
        if name in ("Hamming", "Jaccard"):   # discrete distances: break the frequent ties at random
            D = D + 1e-9 * rng.random(D.shape)
        v, o1 = knn_values(D, test, Yv, Yn, ks)
        for k in ks:
            vals[k][test] = v[k]
        nn[test] = o1
        if with_ali:
            ali[test] = alignment(D, test, src)
    return vals, nn, ali


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--icml-root", required=True, type=Path)
    ap.add_argument("--task", required=True, choices=RB.DEFAULT_TASKS)
    ap.add_argument("--out", default="resultados", type=Path)
    a = ap.parse_args()
    out = a.out.resolve()
    root = a.icml_root.resolve()
    sys.path.insert(0, str(root / "src" / "experiments" / "analysis"))
    os.chdir(root)
    import evaluate_metatask as EM

    folder, opt, _ = RB.TASKS[a.task]
    task = root / folder
    f = np.load(task / "data" / "meta_task.npz", allow_pickle=False)
    names = [str(x) for x in f["names"]]
    fl = EM.splits_folds(root / opt["splits"], names) if opt["splits"] else EM.folds(len(names))
    EM.DROP_MISSING.clear()
    EM.MISSING.clear()
    EM.DROP_MISSING.update(opt.get("drop", []))
    reps = EM.load_reps(task, names, [root / d for d in opt["fold_dirs"]], fl)
    keep = np.array([x not in EM.MISSING for x in names])
    if not keep.all():
        names, fl, reps = EM.drop_datasets(keep, names, fl, reps)
    reps = {r: reps[r] for r in RB.REPS if r in reps and r != "Random"}
    Y = RB.task_matrix(EM, f, pd.read_csv(task / "data" / "config_grid.csv"), opt)[0][keep]
    if opt["normalized"]:
        Y = EM.norm_rows(Y)
    Yv = Y
    Yn = Y.copy() if opt["raw"] else EM.norm_rows(Y)
    n = len(names)
    best_of = [np.flatnonzero(np.isclose(Yn[j], Yn[j].max())) for j in range(n)]
    src = np.array([[Yv[i, best_of[j]].mean() for j in range(n)] for i in range(n)])
    test_fold = np.empty(n, int)
    for k, (_, test, _, _) in enumerate(fl):
        test_fold[test] = k
    rng = np.random.default_rng(0)
    # mean value of random neighbors with the same k, taken from random_baselines.py (summary: v - d of any row), so the
    # gains are those of Table II
    M = pd.read_csv(out / f"summary_{a.task}.csv").set_index("rep")
    rnd = {k: M.loc["Oracle", f"v{k}"] - M.loc["Oracle", f"d{k}"] for k in K_TEST}
    rows, perk = [], {}
    for name in DISTS:
        null = {k: np.empty(NULL_REPS) for k in K_TEST}
        for r in range(NULL_REPS):
            Zr = EM.scale_cols(rng.uniform(-1, 1, size=(n, 32)))
            v, _, _ = per_target([Zr] * len(fl), fl, test_fold, name, Yv, Yn, src, rng, K_TEST, with_ali=False)
            for k in K_TEST:
                null[k][r] = v[k].mean()
        res = {}
        for rep, Zs in reps.items():
            res[rep] = per_target(Zs, fl, test_fold, name, Yv, Yn, src, rng, K_TEST)
            perk[(rep, name)] = res[rep][0]
        ps = {k: RB.holm([RB_p(res[rep][0][k].mean(), null[k]) for rep in res]) for k in K_TEST}
        for j, rep in enumerate(res):
            v, nn, ali = res[rep]
            row = dict(rep=rep, dist=name, ali=np.nanmean(ali))
            for k in K_TEST:
                row.update({f"v{k}": v[k].mean(), f"d{k}": v[k].mean() - rnd[k], f"p{k}": ps[k][j]})
            row["nn"] = nn
            rows.append(row)
        print(f"{a.task} {name} done", flush=True)
    S = pd.DataFrame(rows)
    eu = {r.rep: r.nn for r in S.itertuples() if r.dist == "Euclidean"}
    S["chg1"] = [float(np.mean(r.nn != eu[r.rep])) for r in S.itertuples()]
    S = S.drop(columns="nn")
    # does the distance change the value at all? Friedman over targets across the eight distances, Holm over reps
    for k in K_TEST:
        reps_ = list(reps)
        ps = RB.holm([friedmanchisquare(*[perk[(rep, d)][k] for d in DISTS]).pvalue for rep in reps_])
        S[f"p_dist{k}"] = S.rep.map(dict(zip(reps_, ps)))
    S.to_csv(out / f"distances_{a.task}.csv", index=False)
    # check: the Euclidean rows must reproduce random_baselines.py
    e = S[S.dist == "Euclidean"].set_index("rep")
    diff = max(abs(e.loc[r, f"v{k}"] - M.loc[r, f"v{k}"]) for r in e.index for k in K_TEST)
    print(f"{a.task}: max |Euclidean 1-NN here - random_baselines| = {diff:.2e}", flush=True)


def RB_p(obs, null):
    c = null.mean()
    return (1 + np.sum(np.abs(null - c) >= abs(obs - c) - 1e-15)) / (len(null) + 1)


if __name__ == "__main__":
    main()
