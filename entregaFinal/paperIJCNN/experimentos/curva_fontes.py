"""Do the representations that learn from past results improve with more training datasets? Lesson 4 of the IJCNN paper
asks for meta-tasks with many more datasets; the simulated review (07/12/2026) asked for a curve that tests it.

TRIO, MetaBu and the encoder of Zajko and Woznica were retrained on 25, 50 and 75% of the training datasets of each
fold (validation and test datasets unchanged; fila_curva_fontes.sh; HPO at 20/40/60 of 80 for TRIO and MetaBu comes
from the curves of 08/11, same runners and seeds), on HPO, PIPES and Meta-IR. For each fraction, plus the official runs
(100%), the script scores the k-NN exactly as random_baselines.py does (every target embedded by the extractor of its
test fold, every other dataset a source): the gain over random neighbors at k = 1, 10 and 30, in points, and the
alignment (minus the Spearman correlation between the distance to each source and the value of its best configuration
on the target). The 100% rows must reproduce resultados/summary_<T>.csv, which the script checks.

Usage: python curva_fontes.py --icml-root "<path to ICML 2027>"
Output: resultados/curva_fontes.csv (task, rep, pct, d1, d10, d30, ali) and the printed table.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import random_baselines as RB  # noqa: E402

TASKS = {"HPO": "hpo", "PIPES": "pipes", "IR": "ir"}
REPS = ["TRIO", "MetaBu", "Zajko"]
PCTS = [25, 50, 75]
HPO_N = {25: 20, 50: 40, 75: 60}
K = [1, 10, 30]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--icml-root", required=True, type=Path)
    ap.add_argument("--out", default=HERE / "resultados", type=Path)
    a = ap.parse_args()
    out = a.out.resolve()
    root = a.icml_root.resolve()
    bl = root / "src" / "experiments" / "baselines"
    sys.path.insert(0, str(root / "src" / "experiments" / "analysis"))
    os.chdir(root)
    import evaluate_metatask as EM
    rows = []
    for name, sub in TASKS.items():
        folder, opt, _ = RB.TASKS[name]
        task = root / folder
        f = np.load(task / "data" / "meta_task.npz", allow_pickle=False)
        names = [str(x) for x in f["names"]]
        Yall, grid = RB.task_matrix(EM, f, RB.load_grid(task, opt), opt)
        fl = EM.splits_folds(root / opt["splits"], names) if opt["splits"] else EM.folds(len(names))
        EM.DROP_MISSING.clear()
        EM.MISSING.clear()
        reps = EM.load_reps(task, names, [root / d for d in opt["fold_dirs"]], fl)
        assert not EM.MISSING
        Y = Yall
        if opt["normalized"]:
            Y = EM.norm_rows(Y)
        Yv, Yn = Y, (Y.copy() if opt["raw"] else EM.norm_rows(Y))
        n = len(names)
        allidx = np.arange(n)
        best_of = [np.flatnonzero(np.isclose(Yn[j], Yn[j].max())) for j in range(n)]
        src = np.array([[Yv[i, best_of[j]].mean() for j in range(n)] for i in range(n)])
        test_fold = np.empty(n, int)
        for k, (_, test, _, _) in enumerate(fl):
            test_fold[test] = k
        S = pd.read_csv(HERE / "resultados" / f"summary_{name}.csv").set_index("rep")
        rnd = {k: S.loc["Oracle", f"v{k}"] - S.loc["Oracle", f"d{k}"] for k in K}

        def score(Zs):
            v = {k: np.empty(n) for k in K}
            ali = np.empty(n)
            for i in allidx:
                Z = Zs[test_fold[i]]
                o = np.delete(allidx, i)
                d = np.linalg.norm(Z[o] - Z[i], axis=1)
                order = o[np.argsort(d, kind="stable")]
                for k in K:
                    v[k][i] = EM.value(Yv[i], Yn[order[:k]].mean(axis=0))
                so = src[i, o]
                ali[i] = -spearmanr(d, so).statistic if np.ptp(so) > 0 and np.ptp(d) > 0 else np.nan
            return {f"d{k}": 100 * (v[k].mean() - rnd[k]) for k in K} | {"ali": np.nanmean(ali)}

        for rep in REPS:
            r = score(reps[rep])
            assert abs(r["d1"] - 100 * S.loc[rep, "d1"]) < 1e-6 and abs(r["ali"] - S.loc[rep, "ali"]) < 1e-6, (name, rep)
            rows.append(dict(task=name, rep=rep, pct=100, **r))
            for p in PCTS:
                if name == "HPO" and rep != "Zajko":
                    fs = [bl / "curvas" / f"n{HPO_N[p]}" / "hpo" / f"{rep}_split{k}.csv" for k in range(EM.N_FOLDS)]
                elif name == "HPO":
                    fs = [bl / "curvas_pct" / f"p{p}" / "hpo" / f"{rep}_split{k}.csv" for k in range(EM.N_FOLDS)]
                else:
                    fs = [bl / "curvas_pct" / f"p{p}" / sub / rep / f"fold{k}.npz" for k in range(EM.N_FOLDS)]
                if not all(x.exists() for x in fs):
                    print("missing", name, rep, p)
                    continue
                Zs = [EM.scale_cols(EM._read_rep(x, names).to_numpy() if x.suffix == ".csv" else np.load(x)["Z"])
                      for x in fs]
                rows.append(dict(task=name, rep=rep, pct=p, **score(Zs)))
        print(name, "done", flush=True)
    R = pd.DataFrame(rows).sort_values(["task", "rep", "pct"])
    R.to_csv(out / "curva_fontes.csv", index=False)
    print(R.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
