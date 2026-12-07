"""Positive control of the test of Table II (asked by the simulated ICML review, 07/12/2026): does the protocol detect a
representation that does carry information on which sources are useful?

The informative representation is the oracle of random_baselines.py (share of each component value among the b best
configurations of each dataset, read from its own row of Y), degraded by noise: Z = (1 - w) * O + w * R, where O is
the oracle scaled to [0, 1] per column and R is drawn from U(0, 1) with the same shape, for w in W (w = 0 is the
oracle, w = 1 a random representation). Each w is drawn DRAWS times. Every Z is scored by the same k-NN, folds and
normalization as Table II (k = 1, 10, 30), and compared with the same null as Table II: it is detected when its mean
value lies above the centre of the 1,000 random representations by at least the detectable gain (mde05 in
resultados/reviewer_tasks.csv, the 5% two-sided threshold of that null). As a control it gets no Holm correction.
We also report its gain over random neighbors (rnd in reviewer_tasks.csv) and its alignment (minus the Spearman
correlation between distance and the value of each source, as in Table IV).

Usage: python positive_control.py --icml-root <path to ICML-2027> [--tasks HPO TABZILLA PIPES IR SCALING]
Writes resultados/positive_control.csv (one row per task, w, draw and k) and resultados/positive_control_summary.csv.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import random_baselines as RB

W = [0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0]
DRAWS = 10
K = [1, 10, 30]


def run(EM, root, name, T):
    folder, opt, b = RB.TASKS[name]
    task = root / folder
    f = np.load(task / "data" / "meta_task.npz", allow_pickle=False)
    names = [str(x) for x in f["names"]]
    Yall, grid = RB.task_matrix(EM, f, RB.load_grid(task, opt), opt)
    fl = EM.splits_folds(root / opt["splits"], names) if opt["splits"] else EM.folds(len(names))
    EM.DROP_MISSING.clear()
    EM.MISSING.clear()
    EM.DROP_MISSING.update(opt.get("drop", []))
    reps = EM.load_reps(task, names, [root / d for d in opt["fold_dirs"]], fl)   # same datasets as Table II
    keep = np.array([x not in EM.MISSING for x in names])
    Y = Yall[keep]
    if opt["normalized"]:
        Y = EM.norm_rows(Y)
    Yv, Yn = Y, (Y.copy() if opt["raw"] else EM.norm_rows(Y))
    n = len(Y)
    assert n == int(T.loc[name, "n"]), (name, n)
    allidx = np.arange(n)
    best_of = [np.flatnonzero(np.isclose(Yn[j], Yn[j].max())) for j in range(n)]
    src = np.array([[Yv[i, best_of[j]].mean() for j in range(n)] for i in range(n)])
    O = EM.scale_cols(RB.oracle_q(EM.norm_rows(Y), grid, b))
    rng = np.random.default_rng(7)
    rows = []
    for w in W:
        for d in range(1 if w == 0 else DRAWS):
            Z = EM.scale_cols((1 - w) * O + w * rng.uniform(0, 1, size=O.shape))
            vk = {k: np.empty(n) for k in K}
            ali = np.empty(n)
            for i in allidx:
                o = np.delete(allidx, i)
                dist = np.linalg.norm(Z[o] - Z[i], axis=1)
                order = o[np.argsort(dist, kind="stable")]
                for k in K:
                    vk[k][i] = EM.value(Yv[i], Yn[order[:k]].mean(axis=0))
                so = src[i, o]
                ali[i] = -spearmanr(dist, so).statistic if np.ptp(so) > 0 and np.ptp(dist) > 0 else np.nan
            for k in K:
                v = vk[k].mean()
                c, mde = T.loc[name, f"null_mean{k}"], T.loc[name, f"mde05_k{k}"]
                rows.append(dict(task=name, w=w, draw=d, k=k, v=v, gain=v - T.loc[name, f"rnd{k}"],
                                 over_null=v - c, mde=mde, detected=bool(v - c >= mde), ali=np.nanmean(ali)))
        print(name, w, flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--icml-root", required=True, type=Path)
    ap.add_argument("--tasks", nargs="+", default=RB.DEFAULT_TASKS)
    a = ap.parse_args()
    out = Path(__file__).resolve().parent / "resultados"
    T = pd.read_csv(out / "reviewer_tasks.csv").set_index("task")
    root = a.icml_root.resolve()
    sys.path.insert(0, str(root / "src" / "experiments" / "analysis"))
    os.chdir(root)
    import evaluate_metatask as EM
    rows = []
    for name in a.tasks:
        rows += run(EM, root, name, T)
    D = pd.DataFrame(rows)
    D.to_csv(out / "positive_control.csv", index=False)
    S = D.groupby(["task", "w", "k"]).agg(gain=("gain", "mean"), over_null=("over_null", "mean"),
                                          mde=("mde", "first"), detected=("detected", "mean"),
                                          ali=("ali", "mean")).reset_index()
    S.to_csv(out / "positive_control_summary.csv", index=False)
    print(S.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
