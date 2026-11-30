# Entrega final

Artigo no formato do IJCNN 2027, "Dataset Representations in Meta-Learning and the Power of Randomness: A Scoping
Review", seu material suplementar e a apresentação de 15 minutos. O artigo faz uma revisão de escopo (PRISMA-ScR) das
representações aprendidas de datasets para meta-aprendizagem e deriva cinco desafios abertos. Em seguida, testa cada
desafio com o k-NN em cinco meta-tarefas que cobrem três usos clássicos da meta-aprendizagem: otimização de
hiperparâmetros (HPO), seleção de algoritmos (NN vs. GBDT) e projeto de pipelines, com o pipeline para classificação
(MetaML) e para regressão desbalanceada (IR) e a técnica de scaling (Meta-Scaler). Compara as seis representações aprendidas para
meta-aprendizagem de 2020 a 2025 que se aplicam a essas meta-tarefas, mais PyMFE e TabPFN como referências, com
vizinhos aleatórios e representações aleatórias. Também testa a meta-aprendizagem do Auto-sklearn em datasets fora
da sua base de meta-conhecimento.

## Pastas

- `paperIJCNN/`: código do Overleaf (template IEEE conference, `IEEEtran.cls`) e os PDFs compilados.
  - `main.tex` e `main.pdf`: o artigo, 7 páginas com as referências (6 da regra do IJCNN mais uma das páginas extras
    autorizadas para a revisão de escopo).
  - `supplementary.tex` e `supplementary.pdf`: material suplementar (protocolo e fluxo PRISMA-ScR da revisão, dados
    extraídos, configurações das representações, testes, alinhamento, ajuste aos datasets de treino, métricas de
    distância e o experimento do Auto-sklearn).
  - `refs.bib`: referências dos dois documentos.
  - `img/venn.tex`: Fig. 1 (TikZ), métodos da revisão em três conjuntos e linha do tempo.
  - `img/metatargets.pdf`: Fig. 2a, distribuição do meta-alvo (melhor configuração de cada dataset) por meta-tarefa.
  - `img/alignment.pdf`: Fig. 2b (embaixo da Fig. 2a), alinhamento das distâncias com a utilidade, com a faixa das oito métricas.
  - `img/random_k.pdf`: Fig. 3, valor do k-NN contra k nas quatro meta-tarefas, na mesma escala, com zoom onde as
    curvas ficam próximas.
  - `tables/`: tabelas geradas a partir dos resultados (`random_results.tex` no artigo; `alignment.tex`,
    `generalization.tex` e `distances.tex` no suplementar).
  - `experimentos/`: código e resultados dos experimentos da Seção IV.
    - `random_baselines.py`: compara o k-NN de cada representação com vizinhos aleatórios e com um conjunto de 1.000
      representações aleatórias (teste de Monte Carlo com Holm), mede o alinhamento com o desempenho e compara o
      alinhamento nos datasets de treino com o dos datasets de teste. Lê os dados e as representações do repositório
      ICML-2027 e reproduz o 1-NN da avaliação unificada.
    - `distances.py`: refaz o k-NN com oito métricas de distância (Euclidiana, Manhattan, Chebyshev, Minkowski com
      p = 0,5, cosseno, Mahalanobis, Hamming e Jaccard).
    - `transfer.py`: quanto vale em cada dataset a configuração boa em média (texto da Seção IV-B).
    - `robustness.py`: intervalos por bootstrap, k-NN ponderado pela distância, teste de permutação entre os grupos
      de representações e sensibilidade do nulo à dimensão da representação aleatória (suplementar).
    - `automl/`: Auto-sklearn 2.0 contra portfólio e política aleatórios (`rodar_askl2.py`, fila `fila_askl2.sh` e
      instalação `setup_wsl.sh`, no WSL). Roda há cerca de um dia de CPU; os resultados entram em `automl/resultados/`.
    - `tabelas.py`, `fig_metatargets.py`, `fig_random_k.py` e `fig_alignment.py`: geram `tables/`, a Fig. 2 (a e b) e a Fig. 3.
    - `resultados/`: saídas (`summary_<TAREFA>.csv`, `kcurve_<TAREFA>.csv`, `distances_<TAREFA>.csv`,
      `random_baselines_<TAREFA>.txt` e os logs). `random_baselines.py --tasks IR` roda uma tarefa só.
- `apresentacao/`: os 14 slides, com notas do apresentador. A versão editável está no Google Slides. Os slides
  seguem uma versão anterior do artigo e precisam ser refeitos para a versão atual.
  - `apresentacao.pptx` e `apresentacao.pdf`: exportados do Google Slides; o `.pptx` traz as notas.
  - `build_pptx.py`: gerou a primeira versão do `.pptx` enviada ao Google Slides.
  - `versao_html/`: a mesma apresentação em HTML.

## Como reproduzir

Experimentos (Python do ambiente do repositório ICML-2027, em CPU; `random_baselines.py` leva cerca de 25 minutos e
`distances.py`, rodado em paralelo para as quatro tarefas, cerca de 30 minutos):

```
cd paperIJCNN/experimentos
python random_baselines.py --icml-root "<caminho do repositório ICML-2027>" --out resultados
python distances.py --icml-root "<caminho do repositório ICML-2027>" --task HPO --out resultados
python distances.py --icml-root "<caminho do repositório ICML-2027>" --task TABZILLA --out resultados
python distances.py --icml-root "<caminho do repositório ICML-2027>" --task METAML --out resultados
python distances.py --icml-root "<caminho do repositório ICML-2027>" --task IR --out resultados
python distances.py --icml-root "<caminho do repositório ICML-2027>" --task SCALING --out resultados
python robustness.py --icml-root "<caminho do repositório ICML-2027>" --task <TAREFA> --out resultados   # cada tarefa
python robustness.py --group-test --out resultados
python tabelas.py resultados ../tables
python fig_metatargets.py "<caminho do repositório ICML-2027>" ../img/metatargets.pdf
python fig_random_k.py resultados ../img/random_k.pdf
python fig_alignment.py resultados ../img/alignment.pdf
python transfer.py "<caminho do repositório ICML-2027>" resultados
```

Artigo e suplementar (pdfLaTeX e BibTeX):

```
cd paperIJCNN
latexmk -pdf main.tex
latexmk -pdf supplementary.tex
```

O experimento do Auto-sklearn está em `../Entrega4/hpo/` (Atividade 4).
