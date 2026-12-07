"""Robustness checks of the IJCNN paper (supplementary material).

  R1  bootstrap 95% intervals over targets (2,000 resamples) of the gain of the k-NN over random neighbors with the same
      k (k = 1, 10, 30) and of the alignment, per representation. The resampling ignores the dependence between the
      targets of one embedding, so the intervals describe the spread over datasets; the tests of the paper stay the
      Monte Carlo ones;
  R2  k-NN weighted by inverse distance (w_j = 1 / d_j over the k nearest datasets): does weighting the nearest
      neighbors recover the signal that the plain mean erases (challenge C2)? Gain over random neighbors and two-sided
      Monte Carlo p against NULL_REPS random representations under the same weighted k-NN, Holm over the representations;
  R4  sensitivity of the null distribution to the dimension of the random representation (8, 32, 128 and 1,024
      dimensions, NULL_REPS each): quantiles of the null and the set of representations above random (Holm p < 0.05)
      under each dimension; the 32-dimensional null is the one of Table II of the paper (the same 1,000 draws), so
      its row repeats that test, and R2 evaluates these same random representations with the weighted k-NN;
  R3  (--group-test, after all tasks) exact permutation test of the difference in mean gain and in mean alignment between
      the representations that learn from past results (TRIO, MetaBu, Zajko and Woznica) and those that see no
      performance (PyMFE, Dataset2Vec, liltab), per meta-task (all splits of the labels) and pooled over the
      meta-tasks (stratified Monte Carlo permutations).
  R1 also covers the controls of Table II of the paper (random representation, constant recommendation and oracle),
  written apart so that they stay out of the counts of R2 and R4 (asked by the authors, 07/12/2026).
The per-target values reproduce random_baselines.py exactly: same loading, folds, normalization and seed, and the same
order of random draws for the random neighbors.
Usage: python robustness.py --icml-root "<path to ICML 2027>" --task HPO --out resultados
       python robustness.py --group-test --out resultados
Outputs: resultados/robust_<TASK>.csv (R1, R2), resultados/robust_ctrl_<TASK>.csv (R1 for the controls),
resultados/robust_null_<TASK>.csv (R4), resultados/robust_groups.csv (R3).
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import distances as DS  # noqa: E402
import random_baselines as RB  # noqa: E402

K_TEST = [1, 10, 30]
NULL_REPS = 1000   # as in random_baselines.py
BOOT = 2000
DIMS = [8, 32, 128, 1024]
PAST = ["TRIO", "MetaBu", "Zajko"]                 # learn from past results
NOPERF = ["PyMFE", "D2V", "liltab"]                 # see no performance


def load(EM, root, name):
    folder, opt, b = RB.TASKS[name]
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
    ctrl = {"Random": reps["Random"]} if "Random" in reps else {}
    reps = {r: reps[r] for r in RB.REPS if r in reps and r != "Random"}
    Yall, grid = RB.task_matrix(EM, f, RB.load_grid(task, opt), opt)
    Y = Yall[keep]
    if opt["normalized"]:
        Y = EM.norm_rows(Y)
    Yv = Y
    Yn = Y.copy() if opt["raw"] else EM.norm_rows(Y)
    # the oracle of random_baselines.py: share of each component value among the b best configurations of each dataset
    ctrl["Oracle"] = [EM.scale_cols(RB.oracle_q(EM.norm_rows(Y), grid, b))] * EM.N_FOLDS
    return names, fl, reps, Yv, Yn, ctrl


def random_neighbors(EM, Yv, Yn, src):
    """Per-target value of random neighbors, with the draws of random_baselines.py (same seed and order)."""
    rng = np.random.default_rng(0)
    n = len(Yv)
    allidx = np.arange(n)
    rnd = {}
    for k in RB.K_LIST:
        if k == 1:
            rnd[k] = np.array([src[i, np.delete(allidx, i)].mean() for i in allidx])
        else:
            rnd[k] = np.array([np.mean([EM.value(Yv[i], Yn[rng.choice(np.delete(allidx, i), k, replace=False)]
                                                 .mean(axis=0)) for _ in range(RB.DRAWS)]) for i in allidx])
    return rnd, rng   # rng now stands where random_baselines.py starts drawing its null representations


def weighted_values(Zs, fl, Yv, Yn, ks):
    """k-NN with weights 1/d over the k nearest datasets, each target embedded by the extractor of its test fold."""
    n = len(Yv)
    vals = {k: np.empty(n) for k in ks}
    for f, (_, test, train, _) in enumerate(fl):
        D = DS.dist_matrix(Zs[f], train, "Euclidean")[test]
        D[np.arange(len(test)), test] = np.inf
        order = np.argsort(D, axis=1, kind="stable")
        for k in ks:
            idx = order[:, :k]
            d = np.take_along_axis(D, idx, axis=1)
            w = 1.0 / np.maximum(d, 1e-9)
            w = w / w.sum(axis=1, keepdims=True)
            M = (Yn[idx] * w[:, :, None]).sum(axis=1)
            best = np.isclose(M, M.max(axis=1, keepdims=True))
            vals[k][test] = (Yv[test] * best).sum(axis=1) / best.sum(axis=1)
    return vals


def boot_ci(x, rng):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    m = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(BOOT)])
    return x.mean(), np.quantile(m, 0.025), np.quantile(m, 0.975)


def run_task(EM, root, name, out):
    names, fl, reps, Yv, Yn, ctrl = load(EM, root, name)
    n = len(names)
    best_of = [np.flatnonzero(np.isclose(Yn[j], Yn[j].max())) for j in range(n)]
    src = np.array([[Yv[i, best_of[j]].mean() for j in range(n)] for i in range(n)])
    test_fold = np.empty(n, int)
    for k, (_, test, _, _) in enumerate(fl):
        test_fold[test] = k
    rnd, rng0 = random_neighbors(EM, Yv, Yn, src)
    rng = np.random.default_rng(1)
    rows = []
    # R1 and R2 on the real representations
    plain, wtd = {}, {}
    for rep, Zs in reps.items():
        v, _, ali = DS.per_target(Zs, fl, test_fold, "Euclidean", Yv, Yn, src, rng, K_TEST)
        plain[rep] = v
        wtd[rep] = weighted_values(Zs, fl, Yv, Yn, K_TEST)
        row = dict(rep=rep)
        for k in K_TEST:
            m, lo, hi = boot_ci(v[k] - rnd[k], rng)
            row.update({f"d{k}": m, f"d{k}_lo": lo, f"d{k}_hi": hi,
                        f"w{k}": (wtd[rep][k] - rnd[k]).mean()})
        m, lo, hi = boot_ci(ali, rng)
        row.update(ali=m, ali_lo=lo, ali_hi=hi)
        rows.append(row)
    # R1 for the controls, with its own generator so that the draws above and below stay those of the representations
    rng_c = np.random.default_rng(3)
    allidx = np.arange(n)
    const = np.array([EM.value(Yv[i], Yn[np.delete(allidx, i)].mean(axis=0)) for i in allidx])
    cvals = {"Constant": {k: const for k in K_TEST}}
    for rep, Zs in ctrl.items():
        cvals[rep] = DS.per_target(Zs, fl, test_fold, "Euclidean", Yv, Yn, src, rng_c, K_TEST, with_ali=False)[0]
    crow = []
    for rep in ("Random", "Constant", "Oracle"):
        if rep not in cvals:
            continue
        row = dict(rep=rep)
        for k in K_TEST:
            m, lo, hi = boot_ci(cvals[rep][k] - rnd[k], rng_c)
            row.update({f"d{k}": m, f"d{k}_lo": lo, f"d{k}_hi": hi})
        crow.append(row)
    pd.DataFrame(crow).to_csv(out / f"robust_ctrl_{name}.csv", index=False)
    # null distributions: plain k-NN for each dimension (R4) and weighted k-NN with 32 dimensions (R2)
    # 32 dimensions: the very draws of the null of Table II (generator rng0, continued from the random neighbors), so
    # that row of R4 repeats the test of the paper and R2 uses the same random representations; the other
    # dimensions draw the same number of representations from their own generator (07/12/2026)
    rng_d = np.random.default_rng(4)
    nulls = {}
    wnull = {k: np.empty(NULL_REPS) for k in K_TEST}
    for dim in DIMS:
        nulls[dim] = {k: np.empty(NULL_REPS) for k in K_TEST}
        for r in range(NULL_REPS):
            Zr = EM.scale_cols((rng0 if dim == 32 else rng_d).uniform(-1, 1, size=(n, dim)))
            v, _, _ = DS.per_target([Zr] * len(fl), fl, test_fold, "Euclidean", Yv, Yn, src, rng, K_TEST,
                                    with_ali=False)
            for k in K_TEST:
                nulls[dim][k][r] = v[k].mean()
            if dim == 32:
                w = weighted_values([Zr] * len(fl), fl, Yv, Yn, K_TEST)
                for k in K_TEST:
                    wnull[k][r] = w[k].mean()
    reps_ = list(reps)
    for k in K_TEST:
        ps = RB.holm([DS.RB_p(wtd[rep][k].mean(), wnull[k]) for rep in reps_])
        for row, p in zip(rows, ps):
            row[f"pw{k}"] = p
    R = pd.DataFrame(rows)
    R.to_csv(out / f"robust_{name}.csv", index=False)
    nrows = []
    for dim in DIMS:
        for k in K_TEST:
            ps = RB.holm([DS.RB_p(plain[rep][k].mean(), nulls[dim][k]) for rep in reps_])
            above = [rep for rep, p in zip(reps_, ps) if p < 0.05 and plain[rep][k].mean() > nulls[dim][k].mean()]
            q = nulls[dim][k]
            nrows.append(dict(dim=dim, k=k, null_mean=q.mean(), null_sd=q.std(), null_lo=np.quantile(q, 0.025),
                              null_hi=np.quantile(q, 0.975), above=" ".join(above), n_above=len(above)))
    pd.DataFrame(nrows).to_csv(out / f"robust_null_{name}.csv", index=False)
    print(f"{name} done: n={n}", flush=True)


def group_test(out):
    """R3: exact permutation test of the difference between the two groups, per meta-task and pooled."""
    rng = np.random.default_rng(2)
    S = {t: pd.read_csv(out / f"summary_{t}.csv").set_index("rep") for t in RB.DEFAULT_TASKS}
    rows = []
    for stat in ["d1", "d10", "d30", "ali"]:
        per, obs_all, perms_all = {}, 0.0, []
        for t, s in S.items():
            reps = [r for r in PAST + NOPERF if r in s.index]
            x = s.loc[reps, stat].to_numpy()
            lab = np.array([r in PAST for r in reps])
            obs = x[lab].mean() - x[~lab].mean()
            splits = list(itertools.combinations(range(len(reps)), int(lab.sum())))
            diffs = np.array([x[list(c)].mean() - np.delete(x, list(c)).mean() for c in splits])
            p = (np.abs(diffs) >= abs(obs) - 1e-12).mean()
            per[t] = (obs, p)
            obs_all += obs
            perms_all.append(diffs)
            rows.append(dict(stat=stat, task=t, diff=obs, p=p, n_splits=len(splits)))
        sims = sum(rng.choice(d, 20000) for d in perms_all)
        rows.append(dict(stat=stat, task="pooled", diff=obs_all / len(S),
                         p=(1 + np.sum(np.abs(sims) >= abs(obs_all) - 1e-12)) / 20001, n_splits=20000))
    G = pd.DataFrame(rows)
    G.to_csv(out / "robust_groups.csv", index=False)
    print(G.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--icml-root", type=Path)
    ap.add_argument("--task", choices=list(RB.TASKS))
    ap.add_argument("--group-test", action="store_true")
    ap.add_argument("--out", default="resultados", type=Path)
    a = ap.parse_args()
    out = a.out.resolve()
    if a.group_test:
        group_test(out)
        return
    root = a.icml_root.resolve()
    sys.path.insert(0, str(root / "src" / "experiments" / "analysis"))
    os.chdir(root)
    import evaluate_metatask as EM
    run_task(EM, root, a.task, out)


if __name__ == "__main__":
    main()
