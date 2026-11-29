# Entrega 4: AutoML versus meta-aprendizagem

Material da Atividade 4 de IN1097. Compara as abordagens de meta-aprendizagem da Atividade 3 (otimização de
hiperparâmetros de uma MLP em 120 datasets) com o Auto-sklearn 0.15.0, com e sem meta-aprendizagem, em desempenho e
custo.

## Pastas e arquivos

- `report4.tex`: relatório da atividade (template SBC: `sbc-template.sty`, `sbc.bst`, `sbc-template.bib`,
  `caption2.sty`).
- `hpo/`: protocolo, scripts, resultados e figuras do experimento.
  - `JUSTIFICATIVA_AUTOML.md`: escolha dos sistemas de AutoML.
  - `rodar_automl_hpo.py`, `mlp_gpu.py`, `fila_windows.sh` e `wsl/`: execução (Auto-sklearn no WSL).
  - `analisar_final.py`, `analisar_escolhas.py`: análises (Friedman/Nemenyi, custo, sobreposição com a base do
    Auto-sklearn, escolhas do Auto-sklearn).
  - `resultados/`: resultados brutos (`automl_*.jsonl`, `mlp.jsonl`) e resumos (`final_resumo.txt`).
  - `splits/`: divisão treino/teste de cada dataset.
- `levantamento/`: levantamento dos sistemas de AutoML tabular (Etapa 1) e as referências em BibTeX.

O material do artigo IJCNN anterior (figuras, resultados, código das análises extras e o experimento de AutoML na
regressão desbalanceada) saiu deste repositório em 28/11/2026. O rascunho daquele artigo fica só no Overleaf.
