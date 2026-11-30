"""How much is a good configuration for one dataset worth on another? Numbers of Section IV-B of the IJCNN paper.

For each meta-task, with the same normalization as random_baselines.py:
  best_on_average  value on each dataset of the configuration whose mean normalized performance over the other
                   datasets is highest (what the mean of many random neighbors converges to), as a share of the best
                   value of that dataset (ratio of the means over datasets);
  random_source    value of the best configuration of a random other dataset (the 1-NN with random neighbors), as
                   the same share;
  sum_p2           sum over configurations of the squared share of datasets on which each is the best (ties split),
                   the probability that a random source has the target's best configuration.
Usage: python transfer.py "<path to ICML 2027>" resultados
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import random_baselines as RB  # noqa: E402


def main(root, out):
    root = Path(root).resolve()
    out = Path(out).resolve()
    sys.path.insert(0, str(root / "src" / "experiments" / "analysis"))
    os.chdir(root)
    import evaluate_metatask as EM
    rows = []
    for name in RB.DEFAULT_TASKS:
        folder, opt, _ = RB.TASKS[name]
        f = np.load(root / folder / "data" / "meta_task.npz", allow_pickle=False)
        Y = RB.task_matrix(EM, f, pd.read_csv(root / folder / "data" / "config_grid.csv"), opt)[0]
        if opt["normalized"]:
            Y = EM.norm_rows(Y)
        Yn = Y.copy() if opt["raw"] else EM.norm_rows(Y)
        n = len(Y)
        best = Y.max(axis=1)
        bo = [np.flatnonzero(np.isclose(Yn[j], Yn[j].max())) for j in range(n)]
        src = np.array([[Y[i, bo[j]].mean() for j in range(n)] for i in range(n)])
        rnd = np.array([np.delete(src[i], i).mean() for i in range(n)])
        avg = np.array([EM.value(Y[i], np.delete(Yn, i, axis=0).mean(axis=0)) for i in range(n)])
        top = np.isclose(Y, best[:, None])
        p = (top / top.sum(axis=1, keepdims=True)).sum(axis=0) / n
        rows.append(dict(task=name, best_on_average=avg.mean() / best.mean(), random_source=rnd.mean() / best.mean(),
                         sum_p2=float(np.sum(p ** 2)), random_1nn=rnd.mean()))
    T = pd.DataFrame(rows)
    T.to_csv(out / "transfer.csv", index=False)
    print(T.round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
