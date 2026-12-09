"""Analysis of the Auto-sklearn 2.0 test (rodar_askl2.py): the released system against a random portfolio (tests the
portfolio) and against a random policy (tests the selector), per budget, on all datasets of a meta-task and split by
whether the dataset is in the OpenML meta-base of Auto-sklearn 0.15.0. The overlap comes from
Entrega4/hpo/resultados/sobreposicao_openml.csv for HPO and from resultados/<tarefa>/sobreposicao.csv, written by
sobreposicao_tarefas.py, for NN vs. GBDT (tabzilla), PIPES and Meta-Scaler (scaling).
Wilcoxon signed-rank over datasets (zero differences dropped), Holm over the three budgets of each comparison, meta-task
and group. A failed run (acc_teste not a number) removes its dataset from the comparisons at that budget.
Usage: python analisar_askl2.py [--tarefas hpo,tabzilla,pipes,scaling]
  writes resultados/askl2_resumo.{txt,csv} for HPO, resultados/<tarefa>/askl2_resumo.{txt,csv} for the others and
  resultados/askl2_resumo_tarefas.csv with every meta-task (column tarefa), which tabela_askl2.py reads.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

AQUI = Path(__file__).resolve().parent
RES = AQUI / "resultados"
OV_HPO = AQUI.parents[3] / "Entrega4" / "hpo" / "resultados" / "sobreposicao_openml.csv"
CONDS = {"askl2": "ASKL2", "askl2_randport": "random portfolio", "askl2_randpolicy": "random policy"}
TAREFAS = ["hpo", "tabzilla", "pipes", "scaling"]


def holm(ps):
    m, order, out, mx = len(ps), np.argsort(ps), [None] * len(ps), 0.0
    for j, i in enumerate(order):
        mx = max(mx, min(1.0, (m - j) * ps[i]))
        out[i] = mx
    return out


def pasta(tarefa):
    return RES if tarefa == "hpo" else RES / tarefa


def analisar(tarefa):
    res = pasta(tarefa)
    d = pd.concat([pd.read_json(res / f"askl2_{c}.jsonl", lines=True) for c in CONDS
                   if (res / f"askl2_{c}.jsonl").exists()])
    d["acc_teste"] = pd.to_numeric(d.acc_teste, errors="coerce")
    ov = OV_HPO if tarefa == "hpo" else res / "sobreposicao.csv"
    inside = pd.read_csv(ov).set_index("dataset").na_base.astype(bool)
    rows = []
    for other in ("askl2_randport", "askl2_randpolicy"):
        block = []
        for orc in sorted(d.orcamento.unique()):
            t = d[d.orcamento == orc].pivot_table(index="dataset", columns="sistema", values="acc_teste")
            if other not in t or "askl2" not in t:
                continue
            t = t[["askl2", other]].dropna()
            pol = d[(d.orcamento == orc)].pivot_table(index="dataset", columns="sistema", values="politica",
                                                      aggfunc="first")
            dentro = inside.reindex(t.index).fillna(False).values
            for grp, mask in (("all", np.ones(len(t), bool)), ("in meta-base", dentro), ("outside", ~dentro)):
                diff = (t.askl2 - t[other])[mask]
                nz = diff[diff != 0]
                p = wilcoxon(nz).pvalue if len(nz) > 5 else np.nan
                same = int((pol.loc[diff.index, "askl2"] == pol.loc[diff.index, other]).sum()) \
                    if other == "askl2_randpolicy" and other in pol else None
                block.append({"tarefa": tarefa, "comparison": f"ASKL2 - {CONDS[other]}", "budget": orc,
                              "group": grp, "n": len(diff), "mean_diff_pts": 100 * diff.mean(),
                              "wins": int((diff > 0).sum()), "losses": int((diff < 0).sum()), "p": p,
                              "same_policy": same})
        for grp in ("all", "in meta-base", "outside"):
            sub = [r for r in block if r["group"] == grp]
            for r, ph in zip(sub, holm([r["p"] if r["p"] == r["p"] else 1.0 for r in sub])):
                r["p_holm"] = ph
        rows += block
    out = pd.DataFrame(rows)
    out.drop(columns="tarefa").to_csv(res / "askl2_resumo.csv", index=False)
    lines = [f"Meta-task {tarefa}: {d.dataset.nunique()} datasets, {int(inside.reindex(d.dataset.unique()).sum())}"
             f" in the meta-base\n"]
    for _, r in out.iterrows():
        lines.append(f"{r.comparison:28s} {r.budget:4d}s {r.group:13s} n={r.n:3d} diff={r.mean_diff_pts:+.2f} pts "
                     f"wins={r.wins:3d} losses={r.losses:3d} p={r.p:.3g} pHolm={r.p_holm:.3g}"
                     + (f" same_policy={int(r.same_policy)}"
                        if r.same_policy == r.same_policy and r.same_policy is not None else ""))
    acc = d.groupby(["sistema", "orcamento"]).acc_teste.agg(["mean", "count"])
    lines.append("\nMean accuracy and datasets done per condition and budget:\n" + acc.to_string())
    fails = d[d.acc_teste.isna()].sort_values(["sistema", "orcamento"])
    lines.append(f"\nFailed runs: {len(fails)}")
    lines += [f"  {r.sistema} {r.dataset} {r.orcamento}s" for _, r in fails.iterrows()]
    (res / "askl2_resumo.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines) + "\n")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tarefas", default=",".join(TAREFAS))
    a = ap.parse_args()
    todas = pd.concat([analisar(t) for t in a.tarefas.split(",")])
    todas.to_csv(RES / "askl2_resumo_tarefas.csv", index=False)


if __name__ == "__main__":
    main()
