#!/usr/bin/env bash
# Auto-sklearn 2.0 test (rodar_askl2.py) on the other classification meta-tasks: NN vs. GBDT (tabzilla), PIPES and
# Meta-Scaler (scaling), one task after the other, three conditions in parallel, budgets 30/60/120 s, 4096 MB.
# Start it only when no other heavy run is alive, so the wall-clock budgets are not shared.
# Resumable. Usage (Windows):
#   wsl.exe -e bash -lc "nohup bash <path>/fila_askl2_tarefas.sh > <path>/logs/fila_askl2_tarefas.log 2>&1 &"
cd "$(dirname "$0")"
mkdir -p logs resultados
PY=~/autosklearn-env/bin/python
echo "START $(date)"
for t in tabzilla pipes scaling; do
  for c in askl2 askl2_randport askl2_randpolicy; do
    $PY -W ignore rodar_askl2.py --tarefa $t --condicao $c --orcamentos 30,60,120 --memoria 4096 >> logs/${t}_$c.log 2>&1 &
  done
  wait
  echo "$t done $(date)"
done
echo "END $(date)"
