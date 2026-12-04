"""Analysis of the Auto-sklearn 2.0 test (rodar_askl2.py): the released system against a random portfolio (tests the
portfolio) and against a random policy (tests the selector), per budget, on all 120 datasets of HPO and split by
whether the dataset is in the OpenML meta-dataset of Auto-sklearn 0.15.0 (Entrega4/hpo/resultados/sobreposicao_openml.csv).
Wilcoxon signed-rank over datasets (zero differences dropped), Holm over the three budgets of each comparison.
Usage: python analisar_askl2.py  (writes resultados/askl2_resumo.txt and resultados/askl2_resumo.csv)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

AQUI = Path(__file__).resolve().parent
RES = AQUI / "resultados"
OV = AQUI.parents[3] / "Entrega4" / "hpo" / "resultados" / "sobreposicao_openml.csv"
CONDS = {"askl2": "ASKL2", "askl2_randport": "random portfolio", "askl2_randpolicy": "random policy"}


def holm(ps):
    m, order, out, mx = len(ps), np.argsort(ps), [None] * len(ps), 0.0
    for j, i in enumerate(order):
        mx = max(mx, min(1.0, (m - j) * ps[i]))
        out[i] = mx
    return out


def main():
    d = pd.concat([pd.read_json(RES / f"askl2_{c}.jsonl", lines=True) for c in CONDS if (RES / f"askl2_{c}.jsonl").exists()])
    d["acc_teste"] = pd.to_numeric(d.acc_teste, errors="coerce")
    inside = pd.read_csv(OV).set_index("dataset").na_base
    lines, rows = [], []
    for other in ("askl2_randport", "askl2_randpolicy"):
        block = []
        for orc in sorted(d.orcamento.unique()):
            t = d[d.orcamento == orc].pivot_table(index="dataset", columns="sistema", values="acc_teste")
            if other not in t or "askl2" not in t:
                continue
            t = t[["askl2", other]].dropna()
            pol = d[(d.orcamento == orc)].pivot_table(index="dataset", columns="sistema", values="politica",
                                                      aggfunc="first")
            for grp, mask in (("all", np.ones(len(t), bool)),
                              ("in meta-base", inside.reindex(t.index).fillna(False).values),
                              ("outside", ~inside.reindex(t.index).fillna(False).values)):
                diff = (t.askl2 - t[other])[mask]
                nz = diff[diff != 0]
                p = wilcoxon(nz).pvalue if len(nz) > 5 else np.nan
                same = int((pol.loc[diff.index, "askl2"] == pol.loc[diff.index, other]).sum()) \
                    if other == "askl2_randpolicy" and other in pol else None
                block.append({"comparison": f"ASKL2 - {CONDS[other]}", "budget": orc, "group": grp,
                              "n": len(diff), "mean_diff_pts": 100 * diff.mean(), "wins": int((diff > 0).sum()),
                              "losses": int((diff < 0).sum()), "p": p, "same_policy": same})
        for grp in ("all", "in meta-base", "outside"):
            sub = [r for r in block if r["group"] == grp]
            for r, ph in zip(sub, holm([r["p"] if r["p"] == r["p"] else 1.0 for r in sub])):
                r["p_holm"] = ph
        rows += block
    out = pd.DataFrame(rows)
    out.to_csv(RES / "askl2_resumo.csv", index=False)
    for _, r in out.iterrows():
        lines.append(f"{r.comparison:28s} {r.budget:4d}s {r.group:13s} n={r.n:3d} diff={r.mean_diff_pts:+.2f} pts "
                     f"wins={r.wins:3d} losses={r.losses:3d} p={r.p:.3g} pHolm={r.p_holm:.3g}"
                     + (f" same_policy={int(r.same_policy)}" if r.same_policy == r.same_policy and r.same_policy is not None else ""))
    acc = d.groupby(["sistema", "orcamento"]).acc_teste.agg(["mean", "count"])
    lines.append("\nMean accuracy and datasets done per condition and budget:\n" + acc.to_string())
    fails = d[d.get("falha", pd.Series(False, index=d.index)).fillna(False).astype(bool)]
    lines.append(f"\nFailed runs: {len(fails)}")
    (RES / "askl2_resumo.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
