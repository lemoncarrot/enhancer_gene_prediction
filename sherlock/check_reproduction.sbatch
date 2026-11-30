#!/bin/bash
# Check that helpers/ reproduces data/processed and the final results (tests/check_reproduction.py). CPU only.
#SBATCH --job-name=e2g-check
#SBATCH --partition=normal
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=sherlock/logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH=/home/groups/hanleeji/Virtual_envs/e2g/bin:$PATH HF_HOME=$SCRATCH/.cache/huggingface
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
python -u -m tests.check_reproduction --rebuild-dir "$L_SCRATCH_JOB/rebuild"
