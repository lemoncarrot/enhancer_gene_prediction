#!/bin/bash
# Final comparison, one array task per seed: rows 5, 4, 3b, 3a, then evaluation with rows 1 (distance) and 2 (ABC).
#SBATCH --job-name=e2g-final
#SBATCH --partition=gpu,owners   # owners is preemptible: jobs requeue and resume finished folds
#SBATCH --requeue
#SBATCH -G 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --array=0-2
#SBATCH --output=sherlock/logs/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH=/home/groups/hanleeji/Virtual_envs/e2g/bin:$PATH
nvidia-smi --query-gpu=name,memory.total --format=csv
seed=$SLURM_ARRAY_TASK_ID
root=runs/final

train() {   # train <name> <flags...>; resumes finished folds after a preemption
  local dir=$root/$1-s$seed; shift
  local resume=""
  [[ -f $dir/config.json ]] && resume=--resume
  python -u -m helpers.train "$@" --distance --seed "$seed" --threads "$SLURM_CPUS_PER_TASK" --run-dir "$dir" $resume
}

train full --model attention --re2g-features              # 5  full model
train full-no-pairfeat --model attention                  # 4  full model without pair features
train re2g-hyenadna --model endpoints --re2g-features     # 3b rE2G-like + HyenaDNA, no walks
train re2g --model pairwise --re2g-features               # 3a rE2G-like
python -m helpers.evaluate $root/{full,full-no-pairfeat,re2g-hyenadna,re2g}-s$seed/predictions.parquet \
  --output-dir $root/evaluation-s$seed
