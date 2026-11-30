#!/bin/bash
# Build the e2g environment (preprocessing, training, notebook). Submit from the repo root.
#SBATCH --job-name=e2g-env
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=sherlock/logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
ENV=/home/groups/hanleeji/Virtual_envs/e2g
export CONDA_PKGS_DIRS=$SCRATCH/.cache/conda_pkgs PIP_CACHE_DIR=$SCRATCH/.cache/pip
[[ -x $ENV/bin/python ]] || mamba create -y -p "$ENV" -c conda-forge -c bioconda --override-channels \
  python=3.11 pip numpy=1.26.4 pandas=2.3.3 pyarrow=20.0.0 matplotlib requests pysam pyfaidx samtools hic-straw
# Sherlock has glibc 2.17; torch 2.7 wheels need 2.28, so torch 2.6.0 (CUDA 12.4, manylinux2014) is used here.
"$ENV/bin/python" -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
"$ENV/bin/python" -m pip install -r requirements.txt
"$ENV/bin/python" -m pip freeze > "$ENV/e2g-pip-freeze.txt"
"$ENV/bin/python" -m unittest discover -s tests -t .
