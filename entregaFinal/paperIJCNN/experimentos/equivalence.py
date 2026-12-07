"""Equivalence-style reading of Table II (asked by the simulated ICML review, 07/12/2026), and the filter of the
meta-tasks by their margin.

E1  For every representation, meta-task and k, the 95% bootstrap interval over targets of the gain of the k-NN over
    random neighbors (robustness.py, resultados/robust_<TASK>.csv, 2,000 resamples). Its upper end is the largest gain
    the data still allow, so a gain above it is excluded (one-sided 2.5%, the TOST reading of a 95% interval). We
    report, per meta-task and k, the largest upper end over the six representations, and count the cells whose whole
    interval lies within +-1 pp and +-2 pp (equivalent to random neighbors at that margin).
E2  Margin of each meta-task and k: oracle minus constant recommendation (both as gains over random neighbors, as in
    Table II), against the detectable gain. Columns where that margin exceeds the detectable gain are those where a
    representation as good as the oracle would be detected over the constant; we count the wins of Table II there.

Usage: python equivalence.py   (reads resultados/, writes resultados/equivalence.csv and resultados/equivalence.txt)
"""
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent / "resultados"
TASKS = ["HPO", "TABZILLA", "PIPES", "IR", "SCALING"]
REPS = ["PyMFE", "D2V", "TRIO", "MetaBu", "liltab", "Zajko"]
K = ["1", "10", "30"]


def main():
    T = pd.read_csv(R / "reviewer_tasks.csv").set_index("task")
    rows, lines = [], []
    for t in TASKS:
        B = pd.read_csv(R / f"robust_{t}.csv").set_index("rep").loc[REPS]
        S = pd.read_csv(R / f"summary_{t}.csv").set_index("rep")
        for k in K:
            lo, hi = 100 * B[f"d{k}_lo"], 100 * B[f"d{k}_hi"]
            base = S.loc["Oracle", f"v{k}"] - S.loc["Oracle", f"d{k}"]   # value of random neighbors
            oracle = 100 * S.loc["Oracle", f"d{k}"]
            const = 100 * (T.loc[t, "const"] - base)
            mde = 100 * T.loc[t, f"mde05_k{k}"]
            s = S.loc[REPS]
            wins = int(((s[f"p{k}"] < 0.05) & (s[f"v{k}"] > S.loc["Random", f"null_mean{k}"])).sum())
            rows.append(dict(task=t, k=int(k), max_hi=hi.max(), median_hi=hi.median(), min_lo=lo.min(),
                             equiv1=int(((lo > -1) & (hi < 1)).sum()), equiv2=int(((lo > -2) & (hi < 2)).sum()),
                             excl_hi=int((lo > 0).sum()), oracle=oracle, const=const,
                             margin=oracle - const, mde=mde, room=bool(oracle - const >= mde), wins=wins))
    D = pd.DataFrame(rows)
    D.to_csv(R / "equivalence.csv", index=False)
    lines.append(D.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    r = D[D.room]
    lines.append(f"\nColumns where the oracle exceeds the constant by at least the detectable gain: {len(r)} of {len(D)}; "
                 f"wins there: {r.wins.sum()} of {6 * len(r)} ({r.wins.sum() - r[r.task == 'SCALING'].wins.sum()} "
                 f"of {6 * len(r[r.task != 'SCALING'])} outside Meta-Scaler)")
    lines.append(f"Cells equivalent to random neighbors within 1 pp: {D.equiv1.sum()} of {6 * len(D)}; within 2 pp: "
                 f"{D.equiv2.sum()}; cells whose interval excludes 0 from above: {D.excl_hi.sum()}")
    for t in TASKS:
        x = D[D.task == t]
        lines.append(f"{t}: largest upper end {x.max_hi.max():.1f} pp, median upper end {x.median_hi.median():.1f} pp")
    (R / "equivalence.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
