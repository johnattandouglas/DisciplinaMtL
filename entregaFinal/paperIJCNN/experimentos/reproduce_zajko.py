"""Does our reimplementation of the encoder of Zajko and Woznica (2025) reproduce a number of the original paper?
Asked by the simulated review (07/12/2026): every method reimplemented from its paper should reproduce at least one
number of that paper.

Table 1 of Zajko and Woznica (arXiv:2507.12604) reports the rank correlation between the distances of the encoder
outputs and the distances of the landmarkers (the performance of the configurations of the portfolio) on held-out
datasets: 0.332 (sd 0.030) for the metric encoder that our reimplementation follows (their Eq. 3) and 0.037 (0.024)
for a basic Dataset2Vec. Their data are about 700 OpenML datasets and a portfolio of 100 XGBoost configurations, which
are not released. The closest data we hold is the XGBoost task of liltab, from the same group: 99 UCI datasets and 100
XGBoost configurations scored by AUC (NEW-meta-task-LILTAB of the ICML-2027 repository), where the whole grid is the
portfolio. On it, for every fold, the script takes the test datasets, the embedding of the fold, and the Spearman
correlation over all pairs of these datasets between the Euclidean distance of the embeddings and the Euclidean
distance of their AUC vectors (raw, and min-max scaled per dataset); it reports the mean and the standard deviation
over the five folds. Dataset2Vec (official code, trained once) and the other representations are references, and a
random 32-dimensional representation is the floor.

Usage: python reproduce_zajko.py --icml-root "<path to ICML 2027>"
Output: resultados/reproduce_zajko.csv and the printed table.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
REPS = ["Zajko", "Dida", "TRIO", "MetaBu", "liltab"]


def corr(Z, L):
    return spearmanr(pdist(Z), pdist(L)).statistic


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--icml-root", required=True, type=Path)
    ap.add_argument("--out", default=HERE / "resultados", type=Path)
    a = ap.parse_args()
    ex = a.icml_root / "src" / "experiments"
    m = np.load(ex / "NEW-meta-task-LILTAB" / "data" / "meta_task.npz", allow_pickle=True)
    names = [str(x) for x in m["names"]]
    Y = m["Y"].astype(float)
    lo, hi = np.nanmin(Y, 1, keepdims=True), np.nanmax(Y, 1, keepdims=True)
    Ys = (Y - lo) / np.where(hi > lo, hi - lo, 1)
    base = ex / "fast" / "results" / "liltab_baselines" / "pipes"
    tests = [np.load(base / "Zajko" / f"fold{f}.npz")["test"] for f in range(5)]
    embs = {r: [np.load(base / r / f"fold{f}.npz")["Z"] for f in range(5)] for r in REPS if (base / r).exists()}
    d2v = pd.read_csv(ex / "NEW-meta-task-LILTAB" / "representations" / "D2V.csv", index_col=0)
    d2v.index = d2v.index.astype(str)
    embs["Dataset2Vec (official)"] = [d2v.reindex(names).fillna(d2v.median()).to_numpy(float)] * 5
    rng = np.random.default_rng(0)
    embs["Random"] = [rng.uniform(-1, 1, size=(len(names), 32))] * 5
    rows = []
    for rep, Zs in embs.items():
        raw = [corr(Zs[f][t], np.nan_to_num(Y[t])) for f, t in enumerate(tests)]
        sc = [corr(Zs[f][t], np.nan_to_num(Ys[t])) for f, t in enumerate(tests)]
        rows.append(dict(rep=rep, rho=np.mean(raw), rho_sd=np.std(raw), rho_scaled=np.mean(sc),
                         rho_scaled_sd=np.std(sc), pairs=int(np.mean([len(t) * (len(t) - 1) // 2 for t in tests]))))
    R = pd.DataFrame(rows)
    R.to_csv(a.out / "reproduce_zajko.csv", index=False)
    print(R.round(3).to_string(index=False))
    print("paper (Table 1): metric encoder 0.332 (0.030), basic Dataset2Vec 0.037 (0.024)")


if __name__ == "__main__":
    main()
