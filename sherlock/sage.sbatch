#!/bin/bash
# GNN baselines (GraphSAGE, no walks): 4 layers with the full model's head + features, and 2 layers with a dot product
# only. One array task per seed, then re-evaluation with the existing final runs (rows 3, 4, 6, 7 are only read).
#SBATCH --job-name=e2g-sage
#SBATCH --partition=gpu,owners   # owners is preemptible: jobs requeue and resume finished folds
#SBATCH --requeue
#SBATCH -G 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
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
  python -u -m helpers.train "$@" --seed "$seed" --threads "$SLURM_CPUS_PER_TASK" --run-dir "$dir" $resume
}
train sage-re2g --model sage --distance --re2g-features --layers 4   # 4 GraphSAGE layers + the full model's head and features
train sage --model sage                                              # 2 GraphSAGE layers + dot product only
python -m helpers.evaluate $root/{full,full-no-pairfeat,re2g-hyenadna,re2g,sage-re2g,sage}-s$seed/predictions.parquet \
  --output-dir $root/evaluation-s$seed
