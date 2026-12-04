"""k-curve of the paper's figure on a regular grid of k (1, 5, 10, ..., 60), without the null tests.

Same evaluation as random_baselines.py (fold embeddings, random neighbors with DRAWS draws, random representation,
oracle); the tables at k = 1, 10 and 30 stay in random_baselines.py.
Usage: python kcurve_grid.py --icml-root "D:/Projetos/ICML-2027" --out resultados
Output: resultados/kcurve5_<TASK>.csv (same columns as kcurve_<TASK>.csv), read by fig_random_k.py --grid5.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import random_baselines as RB
import target_ablation as TA

K_GRID = [1] + list(range(5, 61, 5))


def run_task(EM, root, folder, opt, b, rng):
    task = root / folder
    f = np.load(task / "data" / "meta_task.npz", allow_pickle=False)
    grid = RB.task_matrix(EM, f, pd.read_csv(task / "data" / "config_grid.csv"), opt)[1]
    Yv, Yn, reps, test_fold = TA.load(EM, root, folder, opt, keep_random=True)   # the same random representation
    n = len(Yv)
    allidx = np.arange(n)
    reps["Oracle"] = [EM.scale_cols(RB.oracle_q(EM.norm_rows(Yv), grid, b))] * EM.N_FOLDS
    best_of = [np.flatnonzero(np.isclose(Yn[j], Yn[j].max())) for j in range(n)]
    curve = {"k": K_GRID, "random_neighbors": []}
    for k in K_GRID:
        if k == 1:
            v = [np.mean([Yv[i, best_of[j]].mean() for j in np.delete(allidx, i)]) for i in allidx]
        else:
            v = [np.mean([EM.value(Yv[i], Yn[rng.choice(np.delete(allidx, i), k, replace=False)].mean(axis=0))
                          for _ in range(RB.DRAWS)]) for i in allidx]
        curve["random_neighbors"].append(np.mean(v))
    for rep, Zs in reps.items():
        vk = {k: np.empty(n) for k in K_GRID}
        for i in allidx:
            Z = Zs[test_fold[i]]
            o = np.delete(allidx, i)
            order = o[np.argsort(np.linalg.norm(Z[o] - Z[i], axis=1), kind="stable")]
            for k in K_GRID:
                vk[k][i] = EM.value(Yv[i], Yn[order[:k]].mean(axis=0))
        curve[rep] = [vk[k].mean() for k in K_GRID]
    return pd.DataFrame(curve)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--icml-root", required=True, type=Path)
    ap.add_argument("--out", default="resultados", type=Path)
    ap.add_argument("--tasks", nargs="+", default=RB.DEFAULT_TASKS, choices=list(RB.TASKS))
    a = ap.parse_args()
    out = a.out.resolve()
    root = a.icml_root.resolve()
    sys.path.insert(0, str(root / "src" / "experiments" / "analysis"))
    os.chdir(root)
    import evaluate_metatask as EM
    for name in a.tasks:
        folder, opt, b = RB.TASKS[name]
        run_task(EM, root, folder, opt, b, np.random.default_rng(0)).to_csv(out / f"kcurve5_{name}.csv", index=False)
        print(f"== {name} done", flush=True)


if __name__ == "__main__":
    main()
