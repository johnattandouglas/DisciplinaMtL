# Learning curve of the representations that learn from past results (lesson 4 of the IJCNN paper, asked by the
# simulated review on 07/12/2026): TRIO, MetaBu and the encoder of Zajko and Woznica trained on 25, 50 and 75% of the
# training datasets of each fold (validation and test unchanged), on HPO (80 training datasets per fold), PIPES (67)
# and Meta-IR (138). HPO at 20/40/60 for TRIO and MetaBu comes from the curves of 08/11 (baselines/curvas/n<N>), the
# same runners and seeds. Outputs: ICML-2027/src/experiments/baselines/curvas_pct/p<P>/{hpo,pipes,ir}; log in
# baselines/curvas_pct/fila.log. Evaluated by curva_fontes.py. Resumable: a run with all its files is skipped.
# Usage (Git Bash): nohup bash fila_curva_fontes.sh > /dev/null 2>&1 &
cd /d/Projetos/ICML-2027/src/experiments/baselines
export PYTHONIOENCODING=utf-8
PY=../.venv/Scripts/python.exe
mkdir -p curvas_pct
LOG=curvas_pct/fila.log
declare -A N=( [hpo,25]=20 [hpo,50]=40 [hpo,75]=60 [pipes,25]=17 [pipes,50]=34 [pipes,75]=50 [ir,25]=35 [ir,50]=69 [ir,75]=104 )

pronto() {   # pronto <dir> <task> <rep>
  if [ "$2" = hpo ]; then [ "$(ls $1/hpo/${3}_split*.csv 2>/dev/null | wc -l)" -eq 5 ]
  else [ "$(ls $1/$2/$3/fold*.npz 2>/dev/null | wc -l)" -eq 5 ]; fi
}

roda() {     # roda <rep> <task> <pct> <command...>
  local r=$1 t=$2 p=$3; shift 3
  local d=curvas_pct/p$p
  if pronto $d $t $r; then echo "$(date +%T) $r $t $p% already done" >> $LOG; return; fi
  mkdir -p $d
  local t0=$(date +%s)
  "$@" --tarefas $t --n-treino ${N[$t,$p]} --saida $d > $d/${r}_$t.log 2>&1
  echo "$(date +%T) $r $t $p% (N=${N[$t,$p]}) rc=$? $(( $(date +%s) - t0 )) s" >> $LOG
}

echo "$(date +%T) start" >> $LOG
for p in 25 50 75; do
  for t in pipes ir; do roda MetaBu $t $p $PY rodar_metabu.py; done
done
for p in 25 50 75; do
  for t in pipes ir; do roda TRIO $t $p $PY rodar_trio.py --etapa gcn; done
done
for p in 25 50 75; do
  for t in hpo pipes ir; do roda Zajko $t $p $PY rodar_zajko.py; done
done
echo "$(date +%T) END" >> $LOG
