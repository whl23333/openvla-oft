#!/usr/bin/env bash
set -euo pipefail

# Official OpenVLA-OFT + LIBERO-Pro evaluation.
# This checkpoint uses dual-view images, proprio, and an L1 action head.
# Do not use the UniVLA run_libero_pro_eval.py path for this model.

OFT_ROOT="/data/250010208/whl/code/openvla-oft"
LIBERO_SOURCE_PATH="${LIBERO_SOURCE_PATH:-/data/250010208/whl/code/LIBERO-PRO}"
LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-/data/250010208/whl/code/univla_multiview/openvla_finetune_lora_resume_finetune_libero_eval_sample_false/experiments/robot/libero/libero_pro_config}"
CKPT="${CKPT:-/data/share/prismatic_vlms/openvla-7b-finetuned-libero-10}"
BASE_SUITE="${BASE_SUITE:-libero_10}"
PERTURBATIONS="${PERTURBATIONS:-swap,lan,task,env}"
CONDA_ENV="${CONDA_ENV:-univla_libero}"

export LIBERO_SOURCE_PATH
export LIBERO_CONFIG_PATH
export PYTHONPATH="${LIBERO_SOURCE_PATH}:${OFT_ROOT}:${PYTHONPATH:-}"
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-osmesa}"

cd "${OFT_ROOT}"

IFS=',' read -r -a PERTURB_LIST <<< "${PERTURBATIONS}"
for suffix in "${PERTURB_LIST[@]}"; do
  suffix="$(echo "${suffix}" | tr -d '[:space:]')"
  case "${suffix}" in
    position) suffix="swap" ;;
    semantic) suffix="lan" ;;
    environment) suffix="env" ;;
  esac
  suite="${BASE_SUITE}_${suffix}"
  echo "===== Evaluating OpenVLA-OFT on ${suite} ====="
  conda run --no-capture-output -n "${CONDA_ENV}" \
    python experiments/robot/libero/run_libero_eval.py \
      --pretrained_checkpoint "${CKPT}" \
      --task_suite_name "${suite}" \
      --unnorm_key libero_10_no_noops \
      --num_images_in_input 2 \
      --use_proprio True \
      --use_l1_regression True \
      --use_diffusion False \
      --center_crop True \
      --num_open_loop_steps 8 \
      --num_trials_per_task 50 \
      --local_log_dir ./experiments/logs/libero_pro \
      --save_video True \
      "$@"
done
