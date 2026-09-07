#!/usr/bin/env bash
set -euo pipefail

# Official OpenVLA-OFT ALOHA finetune on drawer, cam_high only, no proprio.
# 4 x A800: global batch 32 = 8/GPU * 4 GPU
# ~650-700 steps/epoch on ~21k windows; 25k steps ~= 35-40 epochs.

CONDA_ROOT="${CONDA_ROOT:-/home/sunlids/anaconda3}"
CONDA_ENV="${CONDA_ENV:-univla_libero}"
OFT_ROOT="${OFT_ROOT:-/home/sunlids/whl/openvla-oft}"
VLA_PATH="${VLA_PATH:-/group/ycyang/whl/openvla-7b}"
DATA_ROOT_DIR="${DATA_ROOT_DIR:-/group/ycyang/whl/rlds}"
RUN_ROOT="${RUN_ROOT:-/group/ycyang/whl/aloha_drawer_oft_singleview}"

set +u
source "${CONDA_ROOT}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"
set -u

export PYTHONPATH="${OFT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"
export TF_FORCE_GPU_ALLOW_GROWTH=true
export MASTER_PORT="${MASTER_PORT:-29611}"
export WANDB_MODE="${WANDB_MODE:-offline}"

cd "${OFT_ROOT}"

torchrun --standalone --nnodes 1 --nproc-per-node "${NPROC_PER_NODE:-4}" vla-scripts/finetune.py \
  --vla_path "${VLA_PATH}" \
  --data_root_dir "${DATA_ROOT_DIR}" \
  --dataset_name aloha_drawer_65_demos \
  --run_root_dir "${RUN_ROOT}" \
  --use_l1_regression True \
  --use_diffusion False \
  --use_film False \
  --num_images_in_input 1 \
  --use_proprio False \
  --batch_size "${BATCH_SIZE:-8}" \
  --grad_accumulation_steps "${GRAD_ACCUMULATION_STEPS:-1}" \
  --learning_rate "${LEARNING_RATE:-5e-4}" \
  --num_steps_before_decay "${NUM_STEPS_BEFORE_DECAY:-18000}" \
  --max_steps "${MAX_STEPS:-25005}" \
  --save_freq "${SAVE_FREQ:-2000}" \
  --val_freq "${VAL_FREQ:-2000}" \
  --use_val_set True \
  --save_latest_checkpoint_only False \
  --image_aug True \
  --lora_rank 32 \
  --shuffle_buffer_size "${SHUFFLE_BUFFER_SIZE:-10000}" \
  --wandb_entity "${WANDB_ENTITY:-whl23333-tsinghua-university}" \
  --wandb_project "${WANDB_PROJECT:-aloha_oft_finetuning}" \
  --run_id_note "${RUN_ID_NOTE:-drawer_cam_high_no_proprio}"
