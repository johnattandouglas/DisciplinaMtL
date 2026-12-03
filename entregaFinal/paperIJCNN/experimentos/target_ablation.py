"""Target ablation: the sources keep the real representation and only the target loses its information.

For every representation and every target i, the k-NN keeps the real (fold) embedding of the sources and replaces the
vector of the target by
  uniform   a vector drawn from U(0, 1) in the dimension of the representation (the embeddings are min-max scaled per
            column before the k-NN, so this is U(-1, 1) scaled like the sources);
  permuted  the real vector of another dataset j drawn at random (j leaves the sources, so it is not its own neighbor);
  gaussian  a vector drawn from a Gaussian fitted to the source vectors (mean and covariance).
Each target gets DRAWS draws and the value is their mean. Comparisons, in points (value x 100):
  real - ablated          value of the information specific to the target;
  ablated - random nb.    effect of the geometry of the sources alone (hubs);
  random nb. - mean-best  C2 of the paper (mean-best: the configuration best on average over all other datasets).
hub10: share of the 1-NN picks of the uniform target that fall on the 10 most picked sources (10/n if uniform).

Usage: python target_ablation.py --icml-root "D:/Projetos/ICML-2027" --out resultados
Outputs: resultados/target_ablation_<TASK>.csv and resultados/target_ablation.txt
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import random_baselines as RB

K_TEST = [1] + list(range(5, 31, 5))   # the k-NN averages the neighbors (no vote), so k need not be odd
DRAWS = 50
MODES = ["uniform", "permuted", "gaussian"]


def load(EM, root, folder, opt, keep_random=False):
    task = root / folder
    f = np.load(task / "data" / "meta_task.npz", allow_pickle=False)
    names = [str(x) for x in f["names"]]
    Yall, grid = RB.task_matrix(EM, f, pd.read_csv(task / "data" / "config_grid.csv"), opt)
    fl = EM.splits_folds(root / opt["splits"], names) if opt["splits"] else EM.folds(len(names))
    EM.DROP_MISSING.clear()
    EM.MISSING.clear()
    EM.DROP_MISSING.update(opt.get("drop", []))
    reps = EM.load_reps(task, names, [root / d for d in opt["fold_dirs"]], fl)
    keep = np.array([x not in EM.MISSING for x in names])
    if not keep.all():
        names, fl, reps = EM.drop_datasets(keep, names, fl, reps)
    reps = {r: reps[r] for r in RB.REPS if r in reps and (keep_random or r != "Random")}
    Y = Yall[keep]
    if opt["normalized"]:
        Y = EM.norm_rows(Y)
    Yn = Y.copy() if opt["raw"] else EM.norm_rows(Y)
    test_fold = np.empty(len(Y), int)
    for k, (_, test, _, _) in enumerate(fl):
        test_fold[test] = k
    return Y, Yn, reps, test_fold


def run_task(EM, root, folder, opt, rng):
    Yv, Yn, reps, test_fold = load(EM, root, folder, opt)
    n = len(Yv)
    allidx = np.arange(n)
    kmax = max(K_TEST)

    def vals(i, src, zq):
        d = np.linalg.norm(src[1] - zq, axis=1)
        order = src[0][np.argsort(d, kind="stable")]
        return [EM.value(Yv[i], Yn[order[:k]].mean(axis=0)) for k in K_TEST], order[0]

    rnd = {k: np.empty(n) for k in K_TEST}
    meanbest = np.empty(n)
    for i in allidx:
        o = np.delete(allidx, i)
        meanbest[i] = EM.value(Yv[i], Yn[o].mean(axis=0))
        for k in K_TEST:
            if k == 1:
                rnd[k][i] = np.mean([EM.value(Yv[i], Yn[j]) for j in o])
            else:
                rnd[k][i] = np.mean([EM.value(Yv[i], Yn[rng.choice(o, k, replace=False)].mean(axis=0))
                                     for _ in range(200)])
    rows = []
    for rep, Zs in reps.items():
        real = {k: np.empty(n) for k in K_TEST}
        abl = {m: {k: np.zeros(n) for k in K_TEST} for m in MODES}
        picks = []
        for i in allidx:
            Z = Zs[test_fold[i]]
            dim = Z.shape[1]
            o = np.delete(allidx, i)
            v, _ = vals(i, (o, Z[o]), Z[i])
            for k, x in zip(K_TEST, v):
                real[k][i] = x
            mu, cov = Z[o].mean(axis=0), np.cov(Z[o], rowvar=False).reshape(dim, dim)
            # all draws of a target at once: one factorization of the covariance per target, not per draw
            U = rng.uniform(0, 1, (DRAWS, dim))
            J = rng.choice(o, DRAWS)
            G = rng.multivariate_normal(mu, cov, size=DRAWS, method="eigh")
            for t in range(DRAWS):
                v, first = vals(i, (o, Z[o]), U[t])
                picks.append(first)
                for k, x in zip(K_TEST, v):
                    abl["uniform"][k][i] += x / DRAWS
                oj = o[o != J[t]]
                v, _ = vals(i, (oj, Z[oj]), Z[J[t]])
                for k, x in zip(K_TEST, v):
                    abl["permuted"][k][i] += x / DRAWS
                v, _ = vals(i, (o, Z[o]), G[t])
                for k, x in zip(K_TEST, v):
                    abl["gaussian"][k][i] += x / DRAWS
        cnt = np.bincount(picks, minlength=n)
        row = dict(rep=rep, dim=Zs[0].shape[1], hub10=np.sort(cnt)[::-1][:10].sum() / cnt.sum())
        for k in K_TEST:
            row[f"real{k}"] = 100 * real[k].mean()
            for m in MODES:
                row[f"{m}{k}"] = 100 * abl[m][k].mean()
            row[f"rnd{k}"] = 100 * rnd[k].mean()
        row["meanbest"] = 100 * meanbest.mean()
        rows.append(row)
        print(f"   {rep}: done", flush=True)
    return pd.DataFrame(rows), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--icml-root", required=True, type=Path)
    ap.add_argument("--out", default="resultados", type=Path)
    ap.add_argument("--tasks", nargs="+", default=RB.DEFAULT_TASKS, choices=list(RB.TASKS))
    a = ap.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    root = a.icml_root.resolve()
    sys.path.insert(0, str(root / "src" / "experiments" / "analysis"))
    os.chdir(root)
    import evaluate_metatask as EM
    for name in a.tasks:
        folder, opt, _ = RB.TASKS[name]
        print(f"== {name}", flush=True)
        df, n = run_task(EM, root, folder, opt, np.random.default_rng(0))
        df.to_csv(out / f"target_ablation_{name}.csv", index=False)
        txt = f"== {name}  n={n}  (points; hub10 uniform = {10 / n:.3f})\n" + df.to_string(
            index=False, float_format=lambda x: f"{x:.2f}") + "\n"
        (out / f"target_ablation_{name}.txt").write_text(txt, encoding="utf-8")
    parts = [out / f"target_ablation_{t}.txt" for t in RB.DEFAULT_TASKS]
    (out / "target_ablation.txt").write_text("\n".join(p.read_text(encoding="utf-8") for p in parts if p.exists()),
                                             encoding="utf-8")


if __name__ == "__main__":
    main()
