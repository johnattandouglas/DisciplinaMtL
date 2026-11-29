# Entrega final

Artigo final no formato do IJCNN 2027 e a apresentação de 15 minutos que o resume. O artigo condensa a versão longa do
trabalho e compara catorze representações de datasets com recomendações que não usam representação (a constante das
configurações mais populares e vizinhos ao acaso) em doze meta-tarefas tabulares. Também propõe a margem de melhoria $H$,
calculada só da matriz de desempenho, e o extrator FAST.

## Pastas

- `paperIJCNN/`: código do Overleaf (template IEEE conference, `IEEEtran.cls`) e o PDF compilado.
  - `main.tex`: o artigo, 6 páginas com as referências, o limite sem custo do IJCNN 2027.
  - `refs.bib`: referências.
  - `img/margin_gain.pdf`: figura da margem, gerada por `img/fig_margin_gain.py` a partir das contagens da Tabela I.
  - `img/headroom_k.png`: valor do k-NN contra k (rasterizada a 600 dpi para não embutir fontes Type 3).
  - Texto em vermelho (`\pend{}`) marca resultados que ainda estão rodando.
- `apresentacao/`: os 14 slides (no máximo um por minuto), com notas do apresentador. A versão editável está no
  Google Slides ("Rethinking Dataset Representations in Meta-Learning (IJCNN 2027 talk)", no Google Drive do autor).
  - `apresentacao.pptx` e `apresentacao.pdf`: exportados do Google Slides; o `.pptx` traz as notas.
  - `build_pptx.py`: gerou a primeira versão do `.pptx` enviada ao Google Slides. Os ajustes finais de layout foram
    feitos direto no Google Slides, então a referência é o arquivo de lá.
  - `versao_html/`: a mesma apresentação em HTML (`apresentacao.html`, uma página só, e `apresentacao_html.pdf`, com as
    notas nas últimas páginas). `fonte/` tem os arquivos do deck e `build_deck_html.py` junta `fonte/` no HTML.

## Como compilar

Artigo (pdfLaTeX e BibTeX):

```
cd paperIJCNN
latexmk -pdf main.tex
```

Versão HTML da apresentação (o PDF sai da impressão do HTML no Edge ou no Chrome):

```
cd apresentacao/versao_html
python build_deck_html.py fonte apresentacao.html
msedge --headless=new --no-pdf-header-footer --virtual-time-budget=15000 --print-to-pdf=apresentacao_html.pdf apresentacao.html
```
