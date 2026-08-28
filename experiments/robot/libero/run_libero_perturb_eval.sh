#!/usr/bin/env bash
set -euo pipefail

# Official OpenVLA-OFT LIBERO eval with camera perturbations.
# This is not UniVLA and not LIBERO-Pro BDDL perturbation.
# Sequence: trans ±5cm, trans ±10cm, rot ±5°, rot ±10°, combo ±5cm/±5°.

OFT_ROOT="/data/250010208/whl/code/openvla-oft"
LIBERO_SOURCE_PATH="${LIBERO_SOURCE_PATH:-/data/250010208/whl/code/LIBERO}"
LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-${LIBERO_SOURCE_PATH}/.libero_hw}"
CKPT="${CKPT:-/data/share/prismatic_vlms/openvla-7b-finetuned-libero-10}"
TASK_SUITE="${TASK_SUITE:-libero_10}"
IMAGE_PERTURBATION="${IMAGE_PERTURBATION:-clean}"
CONDA_ENV="${CONDA_ENV:-univla_libero}"

export LIBERO_SOURCE_PATH
export LIBERO_CONFIG_PATH
export PYTHONPATH="${LIBERO_SOURCE_PATH}:${OFT_ROOT}:${PYTHONPATH:-}"
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-osmesa}"

cd "${OFT_ROOT}"

run_one() {
  local camera_perturbation="$1"
  local camera_trans_cm="$2"
  local camera_rot_deg="$3"
  shift 3
  echo "===== OpenVLA-OFT ${TASK_SUITE} camera=${camera_perturbation} trans=${camera_trans_cm}cm rot=${camera_rot_deg}deg ====="
  conda run --no-capture-output -n "${CONDA_ENV}" \
    python experiments/robot/libero/run_libero_perturb_eval.py \
      --pretrained_checkpoint "${CKPT}" \
      --task_suite_name "${TASK_SUITE}" \
      --unnorm_key libero_10_no_noops \
      --num_images_in_input 2 \
      --use_proprio True \
      --use_l1_regression True \
      --use_diffusion False \
      --center_crop True \
      --num_open_loop_steps 8 \
      --image_perturbation "${IMAGE_PERTURBATION}" \
      --camera_perturbation "${camera_perturbation}" \
      --camera_trans_cm "${camera_trans_cm}" \
      --camera_rot_deg "${camera_rot_deg}" \
      --local_log_dir ./experiments/logs/libero_perturb \
      "$@"
}

# trans ±5cm, trans ±10cm, rot ±5°, rot ±10°, combo ±5cm and ±5°
run_one trans-5cm 5.0 0.0 "$@"
run_one trans-10cm 10.0 0.0 "$@"
run_one rot-5 0.0 5.0 "$@"
run_one rot-10 0.0 10.0 "$@"
run_one combo 5.0 5.0 "$@"
