#!/usr/bin/env bash
# Installs Auto-sklearn 0.15.0 (which ships Auto-sklearn 2.0 as autosklearn.experimental.askl2) in the WSL Ubuntu,
# without sudo: Miniforge in ~/miniforge and the environment in ~/autosklearn-env.
# Usage (Windows): wsl.exe -e bash -lc "bash <path>/setup_wsl.sh"
set -e
cd ~
if [ ! -x ~/miniforge/bin/conda ]; then
  curl -fsSL -o mf.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  bash mf.sh -b -p ~/miniforge
fi
if [ ! -x ~/autosklearn-env/bin/python ]; then
  ~/miniforge/bin/conda create -y -p ~/autosklearn-env -c conda-forge python=3.9 swig gxx_linux-64 make \
    "numpy<1.24" "scipy<1.10" "pandas<2" "scikit-learn=0.24.2" psutil
fi
~/autosklearn-env/bin/pip install "auto-sklearn==0.15.0"
~/autosklearn-env/bin/python -c "import autosklearn, sklearn; import autosklearn.experimental.askl2; print('autosklearn', autosklearn.__version__, 'sklearn', sklearn.__version__)"
