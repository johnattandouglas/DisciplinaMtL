#!/usr/bin/env bash
# Queue of the Auto-sklearn 2.0 experiment (WSL): three conditions in parallel, one process each, budgets of 30, 60 and
# 120 s (outer loop, so every dataset has a 30 s result before the 60 s runs start), memory limit 4096 MB per pipeline (as the Auto-sklearn 0.15.0 runs of Atividade 4).
# Resumable (rodar_askl2.py skips the keys already in resultados/). Usage (Windows):
#   wsl.exe -e bash -lc "nohup bash <path>/fila_askl2.sh > <path>/logs/fila_askl2.log 2>&1 &"
cd "$(dirname "$0")"
mkdir -p logs resultados
PY=~/autosklearn-env/bin/python
echo "START $(date)"
for c in askl2 askl2_randport askl2_randpolicy; do
  $PY -W ignore rodar_askl2.py --condicao $c --orcamentos 30,60,120 --memoria 4096 >> logs/$c.log 2>&1 &
done
wait
echo "END $(date)"
