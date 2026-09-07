#!/usr/bin/env bash
set -euo pipefail

# OpenVLA-OFT + original LIBERO camera-pose perturbation eval on libero_10.
# Five settings: trans ±5cm, trans ±10cm, rot ±5°, rot ±10°, combo ±5cm/±5°.
# This is not UniVLA and not LIBERO-Pro BDDL perturbation.

OFT_ROOT="${OFT_ROOT:-/home/sunlids/whl/openvla-oft}"
LIBERO_SOURCE_PATH="${LIBERO_SOURCE_PATH:-/group/ycyang/jfwu/LIBERO}"
LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-${OFT_ROOT}/experiments/robot/libero/libero_config}"
CKPT="${CKPT:-/group/ycyang/whl/openvla-oft/openvla-7b-oft-finetuned-libero-10}"
TASK_SUITE="${TASK_SUITE:-libero_10}"
IMAGE_PERTURBATION="${IMAGE_PERTURBATION:-clean}"
CONDA_ENV="${CONDA_ENV:-univla_libero}"
NUM_TRIALS_PER_TASK="${NUM_TRIALS_PER_TASK:-50}"
SAVE_VIDEO="${SAVE_VIDEO:-False}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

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
mkdir -p ./experiments/logs/libero_perturb

run_one() {
  local camera_perturbation="$1"
  local camera_trans_cm="$2"
  local camera_rot_deg="$3"
  shift 3
  echo "===== OpenVLA-OFT ${TASK_SUITE} camera=${camera_perturbation} trans=${camera_trans_cm}cm rot=${camera_rot_deg}deg gpu=${CUDA_VISIBLE_DEVICES} ====="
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
      --num_trials_per_task "${NUM_TRIALS_PER_TASK}" \
      --image_perturbation "${IMAGE_PERTURBATION}" \
      --camera_perturbation "${camera_perturbation}" \
      --camera_trans_cm "${camera_trans_cm}" \
      --camera_rot_deg "${camera_rot_deg}" \
      --save_video "${SAVE_VIDEO}" \
      --local_log_dir ./experiments/logs/libero_perturb \
      "$@"
}

# trans ±5cm, trans ±10cm, rot ±5°, rot ±10°, combo ±5cm and ±5°
run_one trans-5cm 5.0 0.0 "$@"
run_one trans-10cm 10.0 0.0 "$@"
run_one rot-5 0.0 5.0 "$@"
run_one rot-10 0.0 10.0 "$@"
run_one combo 5.0 5.0 "$@"
