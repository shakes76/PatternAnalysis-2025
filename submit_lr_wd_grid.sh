#!/bin/bash
set -euo pipefail

LR_VALUES=(${LR_VALUES:-3e-4 1e-4 5e-5})
WD_VALUES=(${WD_VALUES:-1e-4 5e-5 1e-5})
EPOCHS=${EPOCHS:-8}

mkdir -p logs

for lr in "${LR_VALUES[@]}"; do
  for wd in "${WD_VALUES[@]}"; do
    ts=$(date +%Y%m%d%H%M%S)
    run_id="lr_${lr}_wd_${wd}_${ts}"
    sbatch --export=ALL,LR=${lr},WD=${wd},RUN_NAME=${run_id},EPOCHS=${EPOCHS} train_adni_grid.slurm
    sleep 1
  done
done
