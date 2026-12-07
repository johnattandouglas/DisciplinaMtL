"""Checks asked by a simulated ICML review of the IJCNN paper (author, 06/12/2026), on the five meta-tasks of the paper.

  R1  constant recommendation: the configuration with the best mean normalized result over all the other datasets,
      recommended to every target, which is the k-NN with every dataset as source; its value against random
      neighbors at k = 1, 10, 30 and 60;
  R2  k chosen by nested validation: in each fold, the k of K_LIST with the best mean value over the datasets outside
      the test fold (leave one out, the other such datasets as sources), then applied to the test datasets of the fold
      with every other dataset as source, as in the paper. Mean difference from the constant recommendation with a 95%
      bootstrap interval over targets, and test against NULL_REPS random representations under the same nested
      choice (two-sided Monte Carlo p, Holm over the five compared representations);
  R3  warm-start: the k nearest sources pass their best configurations to an optimizer, which starts from the best of
      them on the target. Value of that best seed against the exact expectation for k random sources, at k = 10 and
      30 (k = 1 is the 1-NN of the paper), tested against the same random representations, Holm;
  R4  power: the smallest distance from the centre of the null that the test of the paper rejects at k = 1, 10 and 30,
      uncorrected (two-sided 5%) and at the first step of Holm over five representations (two-sided 1%).

The loading, folds, normalization, oracle and scoring are those of random_baselines.py; the averaging k-NN of R2 is
checked against summary_<TASK>.csv (the values of the paper).
Usage: python reviewer_checks.py --icml-root "D:/Projetos/ICML-2027" --out resultados
Outputs: resultados/reviewer_<TASK>.csv (one row per representation), resultados/reviewer_tasks.csv (one row per
meta-task) and resultados/reviewer_checks.txt (readable summary).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from math import lgamma
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parent))
import random_baselines as RB  # noqa: E402

K_LIST = RB.K_LIST            # 1, 5, 10, ..., 60
K_SEED = [10, 30]
K_TEST = RB.K_TEST            # 1, 10, 30
NULL_REPS = RB.NULL_REPS      # 1,000
BOOT = 10_000
CTRL = ("Random", "Oracle")


def ks_values(yrow, rows, ks):
    """Value on the target (row yrow) of the k-NN that averages the first k rows, for every k in ks; ties at the top
    split in expectation, as in evaluate_metatask.value."""
    ks = np.asarray(ks)
    S = np.cumsum(rows[:ks.max()], axis=0)[ks - 1] / ks[:, None]
    m = np.isclose(S, S.max(axis=1, keepdims=True))
    return (m * yrow).sum(axis=1) / m.sum(axis=1)


def expected_max(v, k):
    """Exact expectation of the maximum of k values drawn without replacement from v."""
    v = np.sort(v)
    m = len(v)
    r = np.arange(1, m + 1)
    lw = np.full(m, -np.inf)
    ok = r >= k
    lc = lgamma(m + 1) - lgamma(k + 1) - lgamma(m - k + 1)
    lw[ok] = [lgamma(x) - lgamma(k) - lgamma(x - k + 1) - lc for x in r[ok]]
    return float((np.exp(lw) * v).sum())


def p_null(obs, null):   # two-sided Monte Carlo p around the centre of the null distribution, as in random_baselines
    c = null.mean()
    return (1 + np.sum(np.abs(null - c) >= abs(obs - c) - 1e-15)) / (len(null) + 1)


def load(EM, root, folder, opt, b):
    """Same loading as random_baselines.run_task."""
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
    reps = {r: reps[r] for r in RB.REPS if r in reps}
    Y = Yall[keep]
    if opt["normalized"]:
        Y = EM.norm_rows(Y)
    Yv = Y
    Yn = Y.copy() if opt["raw"] else EM.norm_rows(Y)
    reps["Oracle"] = [EM.scale_cols(RB.oracle_q(EM.norm_rows(Y), grid, b))] * EM.N_FOLDS
    return names, fl, reps, Yv, Yn


def run_task(EM, root, name, folder, opt, b, rng):
    names, fl, reps, Yv, Yn = load(EM, root, folder, opt, b)
    n = len(names)
    allidx = np.arange(n)
    best_of = [np.flatnonzero(np.isclose(Yn[j], Yn[j].max())) for j in range(n)]
    src = np.array([[Yv[i, best_of[j]].mean() for j in range(n)] for i in range(n)])
    kmax = max(K_LIST)

    # R1: the constant recommendation is the k-NN with every other dataset as source
    const = np.array([EM.value(Yv[i], Yn[np.delete(allidx, i)].mean(axis=0)) for i in allidx])
    # R3: exact expectation of the best seed among k random sources
    rnd_seed = {k: np.array([expected_max(src[i, np.delete(allidx, i)], k) for i in allidx]) for k in K_SEED}

    def evaluate(Zs, nested=True):
        """Averaging k-NN at K_TEST, its value with k chosen by nested validation, and the best seed at K_SEED."""
        vk = {k: np.empty(n) for k in K_TEST}
        seed = {k: np.empty(n) for k in K_SEED}
        nest = np.empty(n)
        kstar = []
        for fi, (fit, test, _, _) in enumerate(fl):
            Z = Zs[fi]
            D = cdist(Z, Z)
            np.fill_diagonal(D, np.inf)
            if nested:
                Di = D[np.ix_(fit, fit)]
                order_in = np.argsort(Di, axis=1, kind="stable")[:, :len(fit) - 1]
                kin = [k for k in K_LIST if k <= len(fit) - 1]   # all of K_LIST except on HPO-B (54 datasets)
                score = np.zeros(len(kin))
                for a, i in enumerate(fit):
                    score += ks_values(Yv[i], Yn[fit[order_in[a]]], kin)
                kb = kin[int(np.argmax(score))]
                kstar.append(kb)
            for i in test:
                order = np.argsort(D[i], kind="stable")[:n - 1]
                ks = sorted(set(K_TEST) | ({kb} if nested else set()))
                vals = dict(zip(ks, ks_values(Yv[i], Yn[order], ks)))
                for k in K_TEST:
                    vk[k][i] = vals[k]
                if nested:
                    nest[i] = vals[kb]
                for k in K_SEED:
                    seed[k][i] = src[i, order[:k]].max()
        return vk, nest, kstar, seed

    t0 = time.time()
    null_v = {k: np.empty(NULL_REPS) for k in K_TEST}
    null_nest = np.empty(NULL_REPS)
    null_seed = {k: np.empty(NULL_REPS) for k in K_SEED}
    for r in range(NULL_REPS):
        Zr = EM.scale_cols(rng.uniform(-1, 1, size=(n, 32)))
        vk, nest, _, seed = evaluate([Zr] * EM.N_FOLDS)
        for k in K_TEST:
            null_v[k][r] = vk[k].mean()
        null_nest[r] = nest.mean()
        for k in K_SEED:
            null_seed[k][r] = seed[k].mean()
        if (r + 1) % 100 == 0:
            print(f"   {name}: {r + 1} random representations, {time.time() - t0:.0f} s", flush=True)

    res = {rep: evaluate(Zs) for rep, Zs in reps.items()}
    fam = [r for r in res if r not in CTRL]
    rows = {r: dict(rep=r) for r in res}
    for r, (vk, nest, kstar, seed) in res.items():
        diff = nest - const
        boot = rng.choice(diff, size=(BOOT, n)).mean(axis=1)
        rows[r].update({f"v{k}": vk[k].mean() for k in K_TEST})
        rows[r].update(nested=nest.mean(), kstar="/".join(map(str, kstar)), d_const=diff.mean(),
                       d_const_lo=np.quantile(boot, 0.025), d_const_hi=np.quantile(boot, 0.975))
        for k in K_SEED:
            rows[r].update({f"seed{k}": seed[k].mean(), f"dseed{k}": (seed[k] - rnd_seed[k]).mean()})
    for r, p in zip(fam, RB.holm([p_null(res[r][1].mean(), null_nest) for r in fam])):
        rows[r]["p_nested"] = p
    for k in K_SEED:
        for r, p in zip(fam, RB.holm([p_null(res[r][3][k].mean(), null_seed[k]) for r in fam])):
            rows[r][f"p_seed{k}"] = p
    for c in CTRL:
        if c in res:
            rows[c]["p_nested"] = p_null(res[c][1].mean(), null_nest)
            for k in K_SEED:
                rows[c][f"p_seed{k}"] = p_null(res[c][3][k].mean(), null_seed[k])
    summ = pd.DataFrame(rows.values())

    # R4: smallest |t - centre| that the Monte Carlo test rejects (at most 49 or 9 null draws as extreme)
    task_row = dict(task=name, n=n, const=const.mean(), null_nested=null_nest.mean())
    def allowed(alpha):   # null draws that may be as extreme with p = (1 + count) / (N + 1) <= alpha (49 and 9 for N = 1,000)
        return max(int(np.floor(alpha * (NULL_REPS + 1) - 1 + 1e-9)), 0)

    for k in K_TEST:
        dev = np.sort(np.abs(null_v[k] - null_v[k].mean()))[::-1]
        task_row.update({f"mde05_k{k}": dev[allowed(0.05)], f"mde01_k{k}": dev[allowed(0.01)],
                         f"null_mean{k}": null_v[k].mean()})
    for k in K_SEED:
        task_row.update({f"rnd_seed{k}": rnd_seed[k].mean(), f"null_seed{k}": null_seed[k].mean()})
    return summ, task_row


def main():
    global NULL_REPS
    ap = argparse.ArgumentParser()
    ap.add_argument("--icml-root", required=True, type=Path)
    ap.add_argument("--out", default="resultados", type=Path)
    ap.add_argument("--tasks", nargs="+", default=RB.DEFAULT_TASKS, choices=list(RB.TASKS))
    ap.add_argument("--null", type=int, default=NULL_REPS, help="random representations of the null (smoke tests)")
    ap.add_argument("--tag", default="", help="suffix of reviewer_tasks and reviewer_checks (e.g. _HPOB)")
    a = ap.parse_args()
    NULL_REPS = a.null
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    root = a.icml_root.resolve()
    sys.path.insert(0, str(root / "src" / "experiments" / "analysis"))
    os.chdir(root)
    import evaluate_metatask as EM
    tasks = []
    for name in a.tasks:
        folder, opt, b = RB.TASKS[name]
        summ, trow = run_task(EM, root, name, folder, opt, b, np.random.default_rng(0))
        # random neighbors of the paper (k-curve) and the check of the averaging k-NN against summary_<TASK>.csv
        kc = pd.read_csv(out / f"kcurve_{name}.csv").set_index("k")["random_neighbors"]
        for k in (1, 10, 30, 60):
            trow[f"rnd{k}"] = kc.get(k, np.nan)   # no k = 60 on HPO-B
        paper = pd.read_csv(out / f"summary_{name}.csv").set_index("rep")
        trow["max_check"] = max(abs(summ.set_index("rep").loc[r, f"v{k}"] - paper.loc[r, f"v{k}"])
                                for r in summ.rep if r in paper.index for k in K_TEST)
        summ.to_csv(out / f"reviewer_{name}.csv", index=False)
        tasks.append(trow)
        print(f"== {name} done, max |v here - paper| = {trow['max_check']:.1e}", flush=True)
        T = pd.DataFrame(tasks)
        T.to_csv(out / f"reviewer_tasks{a.tag}.csv", index=False)
    lines = []
    for t in tasks:
        name = t["task"]
        S = pd.read_csv(out / f"reviewer_{name}.csv")
        lines.append(f"== {name}  n={t['n']}  constant={t['const']:.4f}  random neighbors k=1/10/30/60: "
                     f"{t['rnd1']:.4f}/{t['rnd10']:.4f}/{t['rnd30']:.4f}/{t['rnd60']:.4f}  check={t['max_check']:.1e}")
        lines.append("   power, smallest detectable distance from the null centre (pp), 5% / Holm 1%: "
                     + ", ".join(f"k={k} {100 * t[f'mde05_k{k}']:.2f}/{100 * t[f'mde01_k{k}']:.2f}" for k in K_TEST))
        lines.append(f"   best seed of k random sources: k=10 {t['rnd_seed10']:.4f}, k=30 {t['rnd_seed30']:.4f}")
        cols = ["rep", "nested", "kstar", "d_const", "d_const_lo", "d_const_hi", "p_nested",
                "dseed10", "p_seed10", "dseed30", "p_seed30"]
        lines.append(S.reindex(columns=cols).to_string(index=False, float_format=lambda x: f"{x:.4g}"))
        lines.append("")
    (out / f"reviewer_checks{a.tag}.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
