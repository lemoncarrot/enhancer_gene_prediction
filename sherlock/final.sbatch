#!/bin/bash
# Final comparison, one array task per seed: rows 7, 6, 4, 3, the GraphSAGE baseline (row 5), then evaluation with rows 1
# (distance) and 2 (ABC).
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
  python -u -m helpers.train "$@" --seed "$seed" --threads "$SLURM_CPUS_PER_TASK" --run-dir "$dir" $resume
}

train full --model attention --distance --re2g-features              # 7  full model
train full-no-pairfeat --model attention --distance                  # 6  full model without pair features
train re2g-hyenadna --model endpoints --distance --re2g-features     # 4  rE2G-like + HyenaDNA, no walks
train re2g --model pairwise --distance --re2g-features               # 3  rE2G-like
train sage-re2g --model sage --distance --re2g-features --layers 4   # 5  4 GraphSAGE layers + head of row 7
train sage --model sage                                              # GNN baseline: GraphSAGE + dot product only
python -m helpers.evaluate $root/{full,full-no-pairfeat,re2g-hyenadna,re2g,sage-re2g,sage}-s$seed/predictions.parquet \
  --output-dir $root/evaluation-s$seed
