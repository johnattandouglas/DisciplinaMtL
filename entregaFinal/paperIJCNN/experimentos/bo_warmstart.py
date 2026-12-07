"""Warm-start of a real Bayesian optimizer on the HPO meta-task (asked by the simulated review, 07/12/2026).

The paper scores the warm-start of Dataset2Vec, liltab and the encoder of Zajko and Woznica by the best of its k seeds
(reviewer_checks.py). Here a Gaussian-process optimizer continues the search from these seeds, so the comparison covers
the value reached over the iterations of the search. Per target dataset, embedded by the extractor of the fold in which
it is a test dataset (as in random_baselines.py), with every other dataset as a source:
  * initial design: the best configuration of each of the K_SEEDS nearest sources (Euclidean distance after the
    per-column min-max scaling, stable order), ties at random; a configuration already chosen is replaced by the next
    best of the same source;
  * search: GP with a Matern 3/2 kernel with one length scale per input (ARD) plus white noise, hyperparameters refit
    by maximum likelihood at every step, expected improvement over the configurations not yet evaluated (ties at
    random), up to T evaluations in all; the input is the one-hot encoding of the categorical hyperparameters and the
    min-max scaling of the numerical ones, the optimizer of analysis/praticas/search.py of the ICML-2027 repository;
  * score: value of the best configuration evaluated so far (1 - ADTM on HPO, x100), after each evaluation.
Conditions: the six representations and the oracle; random sources (K_SEEDS sources drawn at random, DRAWS draws per
target); the constant portfolio (the K_SEEDS configurations best on average over the other datasets); a cold start
(K_SEEDS configurations drawn at random, DRAWS draws); and NULL random representations (32 dimensions from U(-1, 1)),
the null distribution of the test of the paper (two-sided Monte Carlo p around its centre, Holm over the six).

Usage: python bo_warmstart.py --icml-root "<path to ICML 2027>" [--task HPO] [--null 200] [--jobs 10]
Outputs (resultados/bo_cache/<TASK>/ keeps one file per condition, so a rerun resumes): resultados/bo_<TASK>.csv (mean value at the checkpoints, gain over random sources, p and Holm p per condition)
and resultados/bo_curve_<TASK>.csv (mean value after each evaluation, per condition).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import random_baselines as RB  # noqa: E402

K_SEEDS = 10
T = 50
DRAWS = 10
CHECK = [10, 20, 30, 50]
SIX = ["PyMFE", "D2V", "TRIO", "MetaBu", "liltab", "Zajko"]


def encode(grid):
    X = pd.get_dummies(grid).astype(float).to_numpy()
    lo, span = X.min(axis=0), np.ptp(X, axis=0)
    return (X - lo) / np.where(span > 0, span, 1.0)


def from_sources(srcs, Yn, rng):
    """Best configuration of each source in turn, then the second best of each, ..., until K_SEEDS distinct ones."""
    orders = [np.lexsort((rng.random(Yn.shape[1]), -Yn[j])) for j in srcs]
    chosen, seen, r = [], set(), 0
    while len(chosen) < K_SEEDS:
        for o in orders:
            c = int(o[r])
            if c not in seen:
                chosen.append(c)
                seen.add(c)
                if len(chosen) == K_SEEDS:
                    break
        r += 1
    return np.asarray(chosen)


def gp_predict(X, y, Xall, state):
    kernel = state if state is not None else (
        ConstantKernel(1.0, (1e-2, 1e2)) * Matern(length_scale=np.ones(X.shape[1]), length_scale_bounds=(1e-2, 1e2),
                                                  nu=1.5) + WhiteKernel(1e-2, (1e-6, 1.0)))
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gp.fit(X, y)
        mu, sd = gp.predict(Xall, return_std=True)
    y_std = float(np.ravel(getattr(gp, "_y_train_std", 1.0))[0])
    noise = float(gp.kernel_.k2.noise_level) * y_std ** 2
    return mu, np.sqrt(np.maximum(sd ** 2 - noise, 1e-12)), gp.kernel_


def run_bo(Xenc, y, init, rng):
    """Evaluates init in order, then GP + expected improvement (maximization) up to T evaluations; stops early once the
    best configuration of the grid is found, since the curve of the incumbent no longer changes."""
    obs = [int(c) for c in init[:T]]
    seen = np.zeros(len(y), bool)
    seen[obs] = True
    top = y.max()
    state = None
    while len(obs) < T and y[obs].max() < top - 1e-12:
        mu, sd, state = gp_predict(Xenc[obs], y[obs], Xenc, state)
        imp = mu - y[obs].max()
        z = imp / np.maximum(sd, 1e-9)
        ei = imp * norm.cdf(z) + sd * norm.pdf(z)
        ei[seen] = -np.inf
        nxt = int(rng.choice(np.flatnonzero(ei >= ei.max() - 1e-12)))
        obs.append(nxt)
        seen[nxt] = True
    inc = np.maximum.accumulate(y[obs])
    return np.concatenate([inc, np.full(T - len(inc), inc[-1])])[:T]


def job(name, designs, Xenc, Yv):
    """Incumbent curves of one condition: designs[i] is the initial design of target i (or a list of draws)."""
    t0 = time.time()
    curves = []
    for i, d in enumerate(designs):
        ds = d if isinstance(d, list) else [d]
        cs = [run_bo(Xenc, Yv[i], x, np.random.default_rng(zlib.crc32(f"{name}|{i}|{j}".encode())))
              for j, x in enumerate(ds)]
        curves.append(np.mean(cs, axis=0))
    return name, 100 * np.array(curves), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--icml-root", required=True, type=Path)
    ap.add_argument("--task", default="HPO")
    ap.add_argument("--null", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--out", default=HERE / "resultados", type=Path)
    a = ap.parse_args()
    out = a.out.resolve()
    root = a.icml_root.resolve()
    sys.path.insert(0, str(root / "src" / "experiments" / "analysis"))
    os.chdir(root)
    import evaluate_metatask as EM

    folder, opt, b = RB.TASKS[a.task]
    task = root / folder
    f = np.load(task / "data" / "meta_task.npz", allow_pickle=False)
    names = [str(x) for x in f["names"]]
    Yall, grid = RB.task_matrix(EM, f, RB.load_grid(task, opt), opt)
    fl = EM.splits_folds(root / opt["splits"], names) if opt["splits"] else EM.folds(len(names))
    EM.DROP_MISSING.clear()
    EM.MISSING.clear()
    EM.DROP_MISSING.update(opt.get("drop", []))
    reps = EM.load_reps(task, names, [root / d for d in opt["fold_dirs"]], fl)
    keep = np.array([x not in EM.MISSING for x in names])
    if not keep.all():
        names, fl, reps = EM.drop_datasets(keep, names, fl, reps)
    Y = Yall[keep]
    if opt["normalized"]:
        Y = EM.norm_rows(Y)
    Yv, Yn = Y, (Y.copy() if opt["raw"] else EM.norm_rows(Y))
    n = len(names)
    reps = {r: reps[r] for r in SIX if r in reps}
    reps["Oracle"] = [EM.scale_cols(RB.oracle_q(EM.norm_rows(Y), grid, b))] * EM.N_FOLDS
    Xenc = encode(grid)
    test_fold = np.empty(n, int)
    for k, (_, test, _, _) in enumerate(fl):
        test_fold[test] = k
    allidx = np.arange(n)

    def knn_design(Zs, i, rng):
        Z = Zs[test_fold[i]]
        o = np.delete(allidx, i)
        order = o[np.argsort(np.linalg.norm(Z[o] - Z[i], axis=1), kind="stable")]
        return from_sources(order[:K_SEEDS], Yn, rng)

    rng = np.random.default_rng(7)
    conds = {}
    for rep, Zs in reps.items():
        conds[rep] = [knn_design(Zs, i, rng) for i in allidx]
    conds["Random sources"] = [[from_sources(rng.choice(np.delete(allidx, i), K_SEEDS, replace=False), Yn, rng)
                                for _ in range(DRAWS)] for i in allidx]
    conds["Constant"] = [np.lexsort((rng.random(Yn.shape[1]), -Yn[np.delete(allidx, i)].mean(axis=0)))[:K_SEEDS]
                         for i in allidx]
    conds["Cold start"] = [[rng.choice(Yn.shape[1], K_SEEDS, replace=False) for _ in range(DRAWS)] for i in allidx]
    rng_null = np.random.default_rng(11)
    for q in range(a.null):
        Zq = [EM.scale_cols(rng_null.uniform(-1, 1, size=(n, 32)))] * EM.N_FOLDS
        conds[f"null{q}"] = [knn_design(Zq, i, rng) for i in allidx]
    print(f"{a.task}: n={n}, {len(conds)} conditions, {Xenc.shape[1]} inputs, {a.jobs} jobs", flush=True)

    # one file per condition, so an interrupted run resumes where it stopped
    cache = out / "bo_cache" / a.task
    cache.mkdir(parents=True, exist_ok=True)
    res = {nm: np.load(cache / f"{nm}.npy") for nm in conds if (cache / f"{nm}.npy").exists()}
    t0 = time.time()
    for name, C, sec in Parallel(n_jobs=a.jobs, return_as="generator_unordered")(
            delayed(job)(nm, d, Xenc, Yv) for nm, d in conds.items() if nm not in res):
        res[name] = C
        np.save(cache / f"{name}.npy", C)
        if not name.startswith("null") or len(res) % 20 == 0:
            print(f"{time.time() - t0:7.0f} s  {name:15s} {sec:6.0f} s  ({len(res)}/{len(conds)})", flush=True)

    null = np.array([res[f"null{q}"].mean(axis=0) for q in range(a.null)])   # NULL x T
    base = res["Random sources"].mean(axis=0)
    rows = []
    for t in CHECK:
        nt = null[:, t - 1]
        c = nt.mean()
        ps = {r: (1 + np.sum(np.abs(nt - c) >= abs(res[r][:, t - 1].mean() - c) - 1e-15)) / (len(nt) + 1)
              for r in SIX if r in res}
        hs = dict(zip(ps, RB.holm(list(ps.values()))))
        for name in [r for r in SIX if r in res] + ["Oracle", "Random sources", "Constant", "Cold start"]:
            v = res[name][:, t - 1].mean()
            rows.append(dict(task=a.task, t=t, condition=name, value=v, gain=v - base[t - 1],
                             p=ps.get(name, np.nan), p_holm=hs.get(name, np.nan),
                             above=bool(name in hs and hs[name] < 0.05 and v > c)))
        rows.append(dict(task=a.task, t=t, condition="Random representations (mean)", value=c, gain=c - base[t - 1],
                         p=np.nan, p_holm=np.nan, above=False))
    R = pd.DataFrame(rows)
    R.to_csv(out / f"bo_{a.task}.csv", index=False)
    curve = {name: C.mean(axis=0) for name, C in res.items() if not name.startswith("null")}
    curve["Random representations (mean)"] = null.mean(axis=0)
    pd.DataFrame(curve, index=pd.RangeIndex(1, T + 1, name="t")).to_csv(out / f"bo_curve_{a.task}.csv")
    pd.set_option("display.width", 200)
    print(R.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
