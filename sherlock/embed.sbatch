#!/bin/bash
# HyenaDNA sequence embeddings -> seq_emb column of nodes.parquet.
#SBATCH --job-name=e2g-embed
#SBATCH --partition=gpu,owners   # owners is preemptible; the stage is skipped once seq_emb exists
#SBATCH --requeue
#SBATCH -G 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=sherlock/logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH=/home/groups/hanleeji/Virtual_envs/e2g/bin:$PATH HF_HOME=$SCRATCH/.cache/huggingface
nvidia-smi --query-gpu=name,memory.total --format=csv
python -u -m helpers.preprocess embed
