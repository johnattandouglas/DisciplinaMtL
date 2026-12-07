"""Auto-sklearn 2.0 against random choices of its meta-learned parts (the protocol of Section IV-E of the IJCNN paper).

Auto-sklearn 2.0 (autosklearn.experimental.askl2 in 0.15.0) meta-learns two things: a selector that picks one of eight
policies (holdout or 3/5/10-fold CV, with or without successive halving) from the number of rows and columns, and, for
each policy, a portfolio of 32 configurations that seeds the search. With no metric given, it optimizes accuracy (as
the Auto-sklearn 0.15.0 runs of Section IV-E) and uses the selector and portfolios built for balanced accuracy. Three conditions, on the 120 datasets of HPO with the
holdout split of Atividade 4 (Entrega4/hpo/comum.py: 75% train, 25% test, seed 0), accuracy as metric, budgets of 30, 60
and 120 seconds, one job, seed 0:
  askl2            Auto-sklearn 2.0 as released;
  askl2_randport   the policy chosen by its selector, but the portfolio replaced by configurations of the same number
                   drawn at random from the configuration space (seed from the dataset name);
  askl2_randpolicy a policy drawn at random among the eight (seed from the dataset name), with that policy's portfolio.
The comparison of askl2 with askl2_randport tests the portfolio, and with askl2_randpolicy the selector. Nothing in the
installed package is modified: the random parts are swapped in at run time.
Resumable: one line per (condition, dataset, budget) in resultados/askl2_<condition>.jsonl.
--tarefa runs the same protocol on the datasets of another classification meta-task of the ICML-2027 benchmark
(tabzilla = NN vs. GBDT, 118 datasets; pipes = PIPES, 105; scaling = Meta-Scaler, 382), with the same stratified
75/25 holdout (seed 0, split saved in splits/<tarefa>/); results go to resultados/<tarefa>/askl2_<condition>.jsonl.
Usage (WSL): ~/autosklearn-env/bin/python rodar_askl2.py --condicao askl2 --orcamentos 30,60,120 \
             [--tarefa hpo|tabzilla|pipes|scaling] [--datasets a,b] [--memoria 3072]
"""
import argparse
import hashlib
import json
import os
import pickle
import platform
import shutil
import sys
import time
import traceback
import types
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parents[3] / "Entrega4" / "hpo"))
import comum  # noqa: E402  (datasets and holdout split of Atividade 4)

RES = AQUI / "resultados"
META = AQUI.parents[4] / "ICML-2027" / "meta-tasks"
TAREFAS = {"tabzilla": "tabzilla", "pipes": "pipes", "scaling": "scaling_techniques"}


def nomes_tarefa(tarefa):
    if tarefa == "hpo":
        return comum.nomes()
    with np.load(META / TAREFAS[tarefa] / "data" / "meta_task.npz", allow_pickle=True) as f:
        return [str(n) for n in f["names"]]


def carregar_tarefa(tarefa, nome):
    """(Xtr, ytr, Xte, yte) with the holdout of comum._divisao, saved in splits/<tarefa>/<nome>.npz."""
    if tarefa == "hpo":
        return comum.carregar(nome)
    with np.load(META / TAREFAS[tarefa] / "data" / "datasets" / f"{nome}.npz", allow_pickle=True) as f:
        X, y = f["X"].astype(np.float32), f["y"]
    y = np.unique(y, return_inverse=True)[1].astype(np.int64)
    arq = AQUI / "splits" / tarefa / f"{nome}.npz"
    if arq.exists():
        with np.load(arq) as f:
            tr, te = f["treino"], f["teste"]
    else:
        arq.parent.mkdir(parents=True, exist_ok=True)
        tr, te = comum._divisao(y)
        np.savez_compressed(arq, treino=tr, teste=te)
    return X[tr], y[tr], X[te], y[te]
CTX = {"seed": 0, "policy_index": None}


def semente(nome):
    return int(hashlib.sha256(nome.encode()).hexdigest()[:8], 16)


def preparar(condicao):
    """Swaps the meta-learned part of Auto-sklearn 2.0 for a random one, at run time."""
    import autosklearn.experimental.askl2 as askl2
    if condicao == "askl2_randport":
        def aleatorio(base):
            class Callback(base):
                def __call__(self, scenario_dict, seed, *args, **kwargs):
                    cs = scenario_dict["cs"]
                    cs.seed(CTX["seed"])
                    n = len(self.portfolio)
                    cfgs = cs.sample_configuration(n)
                    cfgs = [cfgs] if n == 1 else cfgs
                    self.portfolio = {str(i): c.get_dictionary() for i, c in enumerate(cfgs)}
                    return super().__call__(scenario_dict, seed, *args, **kwargs)
            return Callback
        askl2.SmacObjectCallback = aleatorio(askl2.SmacObjectCallback)
        askl2.SHObjectCallback = aleatorio(askl2.SHObjectCallback)
    elif condicao == "askl2_randpolicy":
        class Seletor:
            def predict(self, X):
                s = np.zeros((len(X), 8))
                s[:, CTX["policy_index"]] = 1.0
                return s
        askl2.pickle = types.SimpleNamespace(load=lambda fh: Seletor(), dump=pickle.dump, loads=pickle.loads,
                                             dumps=pickle.dumps)
    elif condicao != "askl2":
        raise ValueError(condicao)


def politica(m, X, nome, condicao):
    """Name of the policy that the run used."""
    if condicao == "askl2_randpolicy":
        return m.strategies[CTX["policy_index"]]
    import pandas as pd
    with open(m.selector_files["balanced_accuracy"], "rb") as fh:
        sel = pickle.load(fh)
    mf = pd.DataFrame({nome: [X.shape[1], X.shape[0]]}).transpose()
    return m.strategies[int(np.argmax(sel.predict(mf)))]


def ajustar(condicao, nome, Xtr, ytr, orc, memoria):
    from autosklearn.experimental.askl2 import AutoSklearn2Classifier
    CTX["seed"] = semente(nome) % (2 ** 31)
    CTX["policy_index"] = int(np.random.default_rng(semente(nome)).integers(8))
    pasta = Path("/tmp") / f"askl2_{condicao}_{os.getpid()}"
    shutil.rmtree(pasta, ignore_errors=True)
    m = AutoSklearn2Classifier(time_left_for_this_task=orc, per_run_time_limit=max(orc // 3, 10), n_jobs=1,
                               seed=comum.SEMENTE, memory_limit=memoria, tmp_folder=str(pasta),
                               delete_tmp_folder_after_terminate=True)
    m.fit(Xtr, ytr, dataset_name=nome)
    ens = m.get_models_with_weights()
    desc = {"politica": politica(m, Xtr, nome, condicao), "n_modelos_ensemble": len(ens),
            "n_avaliados": len(m.cv_results_["params"])}
    return m, desc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condicao", required=True, choices=["askl2", "askl2_randport", "askl2_randpolicy"],
                    help="one condition per process: the random swaps patch the module")
    ap.add_argument("--orcamentos", required=True)
    ap.add_argument("--datasets", default="")
    ap.add_argument("--tarefa", default="hpo", choices=["hpo", *TAREFAS])
    ap.add_argument("--memoria", type=int, default=3072)
    a = ap.parse_args()
    condicao = a.condicao
    orcs = [int(x) for x in a.orcamentos.split(",")]
    nomes = a.datasets.split(",") if a.datasets else nomes_tarefa(a.tarefa)
    res = RES if a.tarefa == "hpo" else RES / a.tarefa
    res.mkdir(parents=True, exist_ok=True)
    import autosklearn
    hw = {"cpu": platform.processor() or platform.machine(), "so": platform.platform(), "nucleos": 1,
          "versao": autosklearn.__version__}
    preparar(condicao)
    arq = res / f"askl2_{condicao}.jsonl"
    for orc in orcs:
        for nome in nomes:
            chave = f"{condicao}|{nome}|{orc}"
            if comum.ja_feito(arq, chave):
                continue
            Xtr, ytr, Xte, yte = carregar_tarefa(a.tarefa, nome)
            reg = {"chave": chave, "sistema": condicao, "tarefa": a.tarefa, "dataset": nome, "orcamento": orc, **hw}
            t0 = time.perf_counter()
            try:
                m, desc = ajustar(condicao, nome, Xtr, ytr, orc, a.memoria)
                reg["seg_ajuste"] = time.perf_counter() - t0
                p = np.asarray(m.predict(Xte)).astype(np.int64).ravel()
                reg["acc_teste"] = float((p == yte).mean())
                reg.update(desc)
            except Exception as e:  # noqa: BLE001
                reg["seg_ajuste"] = time.perf_counter() - t0
                reg["erro"] = repr(e)[:500]
                reg["acc_teste"] = "~"
                reg["falha"] = True
                traceback.print_exc()
            comum.gravar(arq, reg)
            print(json.dumps({k: reg.get(k) for k in ("chave", "acc_teste", "seg_ajuste", "politica", "erro")},
                             default=str), flush=True)


if __name__ == "__main__":
    sys.exit(main())
