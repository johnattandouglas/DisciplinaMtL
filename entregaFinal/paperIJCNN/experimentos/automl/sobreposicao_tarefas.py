"""Overlap of the datasets of NN vs. GBDT (tabzilla), PIPES and Meta-Scaler (scaling) with the 208 OpenML datasets of
the meta-base of Auto-sklearn 0.15.0, the list that Entrega4/hpo/wsl/sobreposicao_openml.py extracted for HPO
(Entrega4/hpo/resultados/autosklearn_tarefas.txt, first column of accuracy_multiclass.classification_dense/
feature_values.arff).

tabzilla and PIPES name each dataset <OpenML name>_<id>; the name is matched to the meta-base after lower-casing and
dropping every character that is not a letter or a digit, and the near matches were reviewed by hand (09/12/2026):
  tabzilla  iris (irish), kr-vs-kp (kr-vs-k), segment (skin-segmentation) and visualizing-livestock (stock) are other
            datasets, so they stay outside;
  PIPES     boston holds the same 506 rows of Boston housing as boston_corrected, so it counts as inside; the
            meta-base holds the fri_c0 datasets with 5 features, not the ones with 50, so these stay outside.
Meta-Scaler: D1 to D300 are the synthetic datasets of the ICPR 2010 contest and stay outside. Each of the 82 KEEL
datasets is a binary version of a UCI dataset, often on a subset of its classes; it counts as inside when its source
dataset is in the meta-base (KEEL_FONTE below), which keeps the group outside free of related data.
Usage: python sobreposicao_tarefas.py   (writes resultados/<tarefa>/sobreposicao.csv: dataset, fonte, na_base)
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
BASE = AQUI.parents[3] / "Entrega4" / "hpo" / "resultados" / "autosklearn_tarefas.txt"
META = AQUI.parents[4] / "ICML-2027" / "meta-tasks"
PASTAS = {"tabzilla": "tabzilla", "pipes": "pipes", "scaling": "scaling_techniques"}
FORA = {"tabzilla": set(), "pipes": {"fri_c0_1000_50_904", "fri_c0_500_50_888"}}
DENTRO = {"tabzilla": {}, "pipes": {"boston_853": "boston_corrected"}}
# KEEL family (prefix of the name) -> OpenML name of its source dataset
KEEL_FONTE = {"abalone": "abalone", "cleveland": "heart-c", "dermatology": "dermatology", "ecoli": "ecoli",
              "glass": "glass", "haberman": "haberman", "iris": "iris", "led7digit": "led-display-domain-7digit",
              "new-thyroid": "thyroid-new", "page-blocks": "page-blocks", "pima": "diabetes", "poker": "poker-hand",
              "segment": "segment", "shuttle": "shuttle", "vehicle": "vehicle", "vowel": "vowel",
              "winequality-red": "wine-quality-red", "winequality-white": "wine-quality-white",
              "wisconsin": "breast-w", "yeast": "yeast"}


def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def main():
    base = BASE.read_text().split()
    nb = {norm(b): b for b in base}
    for tarefa, pasta in PASTAS.items():
        with np.load(META / pasta / "data" / "meta_task.npz", allow_pickle=True) as f:
            nomes = [str(n) for n in f["names"]]
        linhas = []
        for n in nomes:
            if tarefa == "scaling":
                if re.fullmatch(r"D\d+", n):
                    fonte = ""
                else:
                    fam = max((k for k in KEEL_FONTE if n.startswith(k)), key=len)
                    fonte = KEEL_FONTE[fam] if KEEL_FONTE[fam] in base else ""
            elif n in DENTRO[tarefa]:
                fonte = DENTRO[tarefa][n]
            elif n in FORA[tarefa]:
                fonte = ""
            else:
                fonte = nb.get(norm(re.sub(r"_\d+$", "", n)), "")
            linhas.append({"dataset": n, "fonte": fonte, "na_base": fonte != ""})
        out = pd.DataFrame(linhas)
        dest = AQUI / "resultados" / tarefa / "sobreposicao.csv"
        out.to_csv(dest, index=False)
        print(f"{tarefa}: {int(out.na_base.sum())} of {len(out)} in the meta-base -> {dest.relative_to(AQUI)}")


if __name__ == "__main__":
    main()
