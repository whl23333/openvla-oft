#!/usr/bin/env bash
set -euo pipefail

# OpenVLA-OFT + LIBERO-Pro evaluation on libero_10.
# Five suites: object, swap(position), lan(semantic), task, env.
# This checkpoint uses dual-view images, proprio, and an L1 action head.

OFT_ROOT="${OFT_ROOT:-/home/sunlids/whl/openvla-oft}"
LIBERO_SOURCE_PATH="${LIBERO_SOURCE_PATH:-/home/sunlids/whl/LIBERO-PRO}"
LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-${OFT_ROOT}/experiments/robot/libero/libero_pro_config}"
CKPT="${CKPT:-/group/ycyang/whl/openvla-oft/openvla-7b-oft-finetuned-libero-spatial}"
BASE_SUITE="${BASE_SUITE:-libero_spatial}"
PERTURBATIONS="${PERTURBATIONS:-swap,object,lan,task,env}"
CONDA_ENV="${CONDA_ENV:-univla_libero_pro}"
NUM_TRIALS_PER_TASK="${NUM_TRIALS_PER_TASK:-50}"
SAVE_VIDEO="${SAVE_VIDEO:-False}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4}"

export LIBERO_SOURCE_PATH
export LIBERO_CONFIG_PATH
export CUDA_VISIBLE_DEVICES
export PYTHONPATH="${LIBERO_SOURCE_PATH}:${OFT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-${CUDA_VISIBLE_DEVICES}}"
export __EGL_VENDOR_LIBRARY_FILENAMES="${__EGL_VENDOR_LIBRARY_FILENAMES:-/usr/share/glvnd/egl_vendor.d/10_nvidia.json}"
export TF_FORCE_GPU_ALLOW_GROWTH="${TF_FORCE_GPU_ALLOW_GROWTH:-true}"
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-3}"
export PYTHONUNBUFFERED=1

mkdir -p "${LIBERO_CONFIG_PATH}"
cat > "${LIBERO_CONFIG_PATH}/config.yaml" <<EOF
assets: ${LIBERO_SOURCE_PATH}/libero/libero/assets
bddl_files: ${LIBERO_SOURCE_PATH}/libero/libero/bddl_files
benchmark_root: ${LIBERO_SOURCE_PATH}/libero/libero
datasets: ${LIBERO_SOURCE_PATH}/libero/datasets
init_states: ${LIBERO_SOURCE_PATH}/libero/libero/init_files
EOF

cd "${OFT_ROOT}"
mkdir -p ./experiments/logs/libero_pro/spatial

IFS=',' read -r -a PERTURB_LIST <<< "${PERTURBATIONS}"
for suffix in "${PERTURB_LIST[@]}"; do
  suffix="$(echo "${suffix}" | tr -d '[:space:]')"
  case "${suffix}" in
    position) suffix="swap" ;;
    semantic) suffix="lan" ;;
    environment) suffix="env" ;;
  esac
  suite="${BASE_SUITE}_${suffix}"
  echo "===== Evaluating OpenVLA-OFT on ${suite} gpu=${CUDA_VISIBLE_DEVICES} ====="
  conda run --no-capture-output -n "${CONDA_ENV}" \
    python experiments/robot/libero/run_libero_eval.py \
      --pretrained_checkpoint "${CKPT}" \
      --task_suite_name "${suite}" \
      --unnorm_key libero_spatial_no_noops \
      --num_images_in_input 2 \
      --use_proprio True \
      --use_l1_regression True \
      --use_diffusion False \
      --center_crop True \
      --num_open_loop_steps 8 \
      --num_trials_per_task "${NUM_TRIALS_PER_TASK}" \
      --local_log_dir ./experiments/logs/libero_pro/spatial \
      --save_video "${SAVE_VIDEO}" \
      "$@"
done
