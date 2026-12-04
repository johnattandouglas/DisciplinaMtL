#!/usr/bin/env bash
cd /mnt/d/Projetos/DisciplinaMtL/entregaFinal/paperIJCNN/experimentos/automl
PY=~/autosklearn-env/bin/python
echo "START $(date)"
$PY -W ignore rodar_askl2.py --condicao askl2_randpolicy --orcamentos 120 --memoria 4096 --datasets libras,low-res-spect,lung-cancer,lymphography,magic,mammographic,miniboone,molec-biol-promoter,molec-biol-splice,monks-1,monks-2,monks-3,mushroom,musk-1,musk-2,nursery,oocytes_merluccius_nucleus_4d,oocytes_merluccius_states_2f,oocytes_trisopterus_nucleus_2f,oocytes_trisopterus_states_5b,optical,ozone,page-blocks,parkinsons,pendigits,pima,pittsburg-bridges-MATERIAL,pittsburg-bridges-REL-L,pittsburg-bridges-SPAN,pittsburg-bridges-T-OR-D,pittsburg-bridges-TYPE,planning,plant-margin,plant-shape >> logs/askl2_randpolicy_redo1.log 2>&1 &
$PY -W ignore rodar_askl2.py --condicao askl2_randpolicy --orcamentos 120 --memoria 4096 --datasets plant-texture,post-operative,primary-tumor,ringnorm,seeds,semeion,soybean,spambase,spect,spectf,statlog-australian-credit,statlog-german-credit,statlog-heart,statlog-image,statlog-landsat,statlog-shuttle,statlog-vehicle,steel-plates,synthetic-control,teaching,thyroid,tic-tac-toe,titanic,twonorm,vertebral-column-2clases,vertebral-column-3clases,wall-following,waveform,waveform-noise,wine,wine-quality-red,wine-quality-white,yeast,zoo >> logs/askl2_randpolicy_redo2.log 2>&1 &
wait
echo "END $(date)"