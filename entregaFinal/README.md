# Entrega final

Artigo no formato do IJCNN 2027, "The Shortcomings of Dataset Representations in Meta-Learning and the Power of
Randomness: A Scoping Review", seu material suplementar e a apresentação de 15 minutos. O artigo faz uma revisão de
escopo (PRISMA-ScR) das representações aprendidas de datasets para meta-aprendizagem e testa, em três meta-tarefas
clássicas (otimização de hiperparâmetros, seleção de algoritmos e recomendação de pipelines), se catorze
representações superam vizinhos aleatórios e uma representação aleatória. Também testa a meta-aprendizagem do
Auto-sklearn em datasets fora da sua base de meta-conhecimento.

## Pastas

- `paperIJCNN/`: código do Overleaf (template IEEE conference, `IEEEtran.cls`) e os PDFs compilados.
  - `main.tex` e `main.pdf`: o artigo, 6 páginas com as referências.
  - `supplementary.tex` e `supplementary.pdf`: material suplementar (protocolo e fluxo PRISMA-ScR da revisão, dados
    extraídos, configurações das representações, testes, alinhamento e o experimento do Auto-sklearn).
  - `refs.bib`: referências dos dois documentos.
  - `img/venn.tex`: Fig. 1 (TikZ), métodos da revisão em três conjuntos e linha do tempo.
  - `img/random_k.pdf`: Fig. 2, valor do k-NN contra k nas três meta-tarefas.
  - `tables/`: tabelas geradas a partir dos resultados (`random_results.tex` no artigo, `alignment.tex` no suplementar).
  - `experimentos/`: código e resultados dos experimentos da Seção IV.
    - `random_baselines.py`: compara cada representação com vizinhos aleatórios, com a representação aleatória e com
      um conjunto de 1.000 representações aleatórias (teste de Monte Carlo com Holm), e mede o alinhamento com o
      desempenho. Lê os dados e as representações do repositório ICML-2027 e reproduz o 1-NN da avaliação unificada.
    - `tabelas.py` e `fig_random_k.py`: geram `tables/` e `img/random_k.pdf`.
    - `resultados/`: saídas (`summary_<TAREFA>.csv`, `kcurve_<TAREFA>.csv`, `random_baselines.txt`).
- `apresentacao/`: os 14 slides, com notas do apresentador. A versão editável está no Google Slides. Os slides
  seguem a versão anterior do artigo (popularidade das configurações) e precisam ser refeitos para a versão atual.
  - `apresentacao.pptx` e `apresentacao.pdf`: exportados do Google Slides; o `.pptx` traz as notas.
  - `build_pptx.py`: gerou a primeira versão do `.pptx` enviada ao Google Slides.
  - `versao_html/`: a mesma apresentação em HTML.

## Como reproduzir

Experimentos (Python do ambiente do repositório ICML-2027, cerca de 5 minutos em CPU):

```
cd paperIJCNN/experimentos
python random_baselines.py --icml-root "<caminho do repositório ICML-2027>" --out resultados
python tabelas.py resultados ../tables
python fig_random_k.py resultados ../img/random_k.pdf
```

Artigo e suplementar (pdfLaTeX e BibTeX):

```
cd paperIJCNN
latexmk -pdf main.tex
latexmk -pdf supplementary.tex
```

O experimento do Auto-sklearn está em `../Entrega4/hpo/` (Atividade 4).
