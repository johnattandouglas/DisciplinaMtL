#!/usr/bin/env bash
# Queue of the next IJCNN runs (07/12/2026): waits until the BO (bo_warmstart.py), the robustness reruns
# (robustness.py) and the learning-curve queue (rodar_{trio,zajko,metabu,liltab}.py) are over, then runs the
# Auto-sklearn 2.0 test on NN vs. GBDT, PIPES and Meta-Scaler (automl/fila_askl2_tarefas.sh, in WSL), so that its
# wall-clock budgets do not share the CPU. Usage (Git Bash): bash fila_proximos.sh > resultados/fila_proximos.log 2>&1
cd "$(dirname "$0")"
busy() {
  powershell.exe -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | ForEach-Object { \$_.CommandLine }" \
    | grep -cE "bo_warmstart|robustness\.py|rodar_(trio|zajko|metabu|liltab)\.py|curva_fontes"
}
echo "WAIT $(date)"
while true; do   # idle twice, two minutes apart, so a gap between two steps of a queue is not taken as the end
  [ "$(busy)" -eq 0 ] && sleep 120 && [ "$(busy)" -eq 0 ] && break
  sleep 300
done
echo "ASKL2 START $(date)"
wsl.exe -e bash -lc "bash /mnt/d/Projetos/DisciplinaMtL/entregaFinal/paperIJCNN/experimentos/automl/fila_askl2_tarefas.sh > /mnt/d/Projetos/DisciplinaMtL/entregaFinal/paperIJCNN/experimentos/automl/logs/fila_askl2_tarefas.log 2>&1"
echo "ASKL2 END $(date)"
