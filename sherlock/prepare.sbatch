#!/bin/bash
# Download the raw inputs, then build crispr/nodes tables, the Hi-C contact cache (streamed from ENCODE), edges and walks.
#SBATCH --job-name=e2g-prepare
#SBATCH --partition=normal
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=sherlock/logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH=/home/groups/hanleeji/Virtual_envs/e2g/bin:$PATH   # python, samtools
python -u -m helpers.download_data
for stage in tables hic graph; do python -u -m helpers.preprocess $stage; done
