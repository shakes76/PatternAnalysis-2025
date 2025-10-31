#!/bin/bash
#SBATCH --job-name=adni_grid
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/grid_%x_%j.out

LR=${LR:-3e-4}
WD=${WD:-1e-4}
EPOCHS=${EPOCHS:-8}
BATCH_SIZE=${BATCH_SIZE:-128}
NUM_WORKERS=${NUM_WORKERS:-8}
OUTPUT_ROOT=${OUTPUT_ROOT:-runs/lr_wd_sweep}
RUN_NAME=${RUN_NAME:-lr_${LR}_wd_${WD}}
LABEL_MAP=${LABEL_MAP:-NC:0,AD:1}
MODEL_NAME=${MODEL_NAME:-convnext_tiny}
IMAGE_SIZE=${IMAGE_SIZE:-224}

source ~/PatternAnalysis-2025/venv/bin/activate
cd ~/PatternAnalysis-2025

python -m recognition.alzheimers_classifier_47488407.train \
  --data-root /home/groups/comp3710/ADNI/AD_NC \
  --splits recognition/alzheimers_classifier_47488407/splits.json \
  --output-dir ${OUTPUT_ROOT}/${RUN_NAME} \
  --label-map ${LABEL_MAP} \
  --batch-size ${BATCH_SIZE} \
  --num-workers ${NUM_WORKERS} \
  --epochs ${EPOCHS} \
  --lr ${LR} \
  --weight-decay ${WD} \
  --amp \
  --model-name ${MODEL_NAME} \
  --image-size ${IMAGE_SIZE}
