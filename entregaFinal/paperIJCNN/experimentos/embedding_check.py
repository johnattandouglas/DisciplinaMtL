"""Did any embedding collapse? Asked by the simulated review (07/12/2026): TRIO never beats random and its gain is
exactly zero in five of the 15 cells of Table II, which could mean that its vectors are (nearly) identical.

For every meta-task of the paper, representation and fold, the script loads the vectors exactly as
random_baselines.py does (after the per-column min-max scaling of the unified evaluation) and reports
  dim        number of columns;
  const      share of constant columns;
  unique     share of distinct rows (rounded to 1e-6);
  erank      effective rank, exp of the entropy of the normalized singular values of the centered matrix;
  tie1       share of targets whose nearest source is tied with another source at the same distance;
  zero1      share of targets whose nearest source is at distance 0;
  top1       share of targets whose nearest source is the most frequent nearest source (hubness);
  dist       mean distance between datasets divided by that of the random representation.
A collapsed embedding has few distinct rows, an effective rank near 1, or many ties at distance 0. Ties matter
because the k-NN of the evaluation breaks them by the order of the datasets (a stable sort).

Usage: python embedding_check.py --icml-root "<path to ICML 2027>" --out resultados
Writes resultados/embedding_check.csv (one row per meta-task, representation and fold) and prints the mean over folds.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import random_baselines as RB  # noqa: E402


def stats(Z, rand_scale):
    n = len(Z)
    const = float(np.mean(np.ptp(Z, axis=0) < 1e-12)) if Z.shape[1] else 1.0
    unique = len(np.unique(np.round(Z, 6), axis=0)) / n
    Zc = Z - Z.mean(axis=0)
    s = np.linalg.svd(Zc, compute_uv=False)
    p = s / s.sum() if s.sum() > 0 else np.ones(1)
    p = p[p > 0]
    erank = float(np.exp(-(p * np.log(p)).sum()))
    D = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(D, np.inf)
    m = D.min(axis=1)
    tie1 = float(np.mean((np.isclose(D, m[:, None], rtol=0, atol=1e-9)).sum(axis=1) > 1))
    zero1 = float(np.mean(m < 1e-9))
    nn = D.argmin(axis=1)
    top1 = float(np.bincount(nn, minlength=n).max() / n)
    off = D[np.isfinite(D)]
    return dict(dim=Z.shape[1], const=const, unique=unique, erank=erank, tie1=tie1, zero1=zero1, top1=top1,
                dist=float(off.mean() / rand_scale))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--icml-root", required=True, type=Path)
    ap.add_argument("--out", default=HERE / "resultados", type=Path)
    ap.add_argument("--tasks", nargs="*", default=RB.DEFAULT_TASKS)
    a = ap.parse_args()
    root = a.icml_root.resolve()
    out = a.out.resolve()
    sys.path.insert(0, str(root / "src" / "experiments" / "analysis"))
    os.chdir(root)
    import evaluate_metatask as EM
    rows = []
    for name in a.tasks:
        folder, opt, _ = RB.TASKS[name]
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
        Zr = reps["Random"][0]
        Dr = np.sqrt(((Zr[:, None, :] - Zr[None, :, :]) ** 2).sum(-1))
        rscale = Dr[~np.eye(len(Zr), dtype=bool)].mean()
        for rep in RB.REPS:
            if rep not in reps:
                continue
            for fold, Z in enumerate(reps[rep]):
                rows.append(dict(task=name, rep=rep, fold=fold, n=len(Z), **stats(np.asarray(Z, float), rscale)))
            if rep == "Random":
                break
        print(name, "done", flush=True)
    R = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    R.to_csv(out / "embedding_check.csv", index=False)
    pd.set_option("display.width", 200)
    print(R.groupby(["task", "rep"], sort=False).mean(numeric_only=True).drop(columns="fold").round(3).to_string())


if __name__ == "__main__":
    main()
