#!/usr/bin/env bash
set -euo pipefail

# Headless smoke test: 5 camera perturbs on original LIBERO + 5 LIBERO-Pro suites.
# Does not run full 50-trial eval. Use the two run_libero_*_eval.sh scripts for that.

OFT_ROOT="${OFT_ROOT:-/home/sunlids/whl/openvla-oft}"
CKPT="${CKPT:-/group/ycyang/whl/openvla-oft/openvla-7b-oft-finetuned-libero-10}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
WITH_POLICY="${WITH_POLICY:-1}"

export CUDA_VISIBLE_DEVICES
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-${CUDA_VISIBLE_DEVICES}}"
export __EGL_VENDOR_LIBRARY_FILENAMES="${__EGL_VENDOR_LIBRARY_FILENAMES:-/usr/share/glvnd/egl_vendor.d/10_nvidia.json}"
export TF_FORCE_GPU_ALLOW_GROWTH=true
export TF_CPP_MIN_LOG_LEVEL=3
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

cd "${OFT_ROOT}"

echo "===== [1/4] original LIBERO env + 5 camera perturbs ====="
LIBERO_SOURCE_PATH=/group/ycyang/jfwu/LIBERO \
LIBERO_CONFIG_PATH="${OFT_ROOT}/experiments/robot/libero/libero_config" \
PYTHONPATH="/group/ycyang/jfwu/LIBERO:${OFT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
conda run --no-capture-output -n univla_libero \
  python experiments/robot/libero/smoke_test_libero_eval.py --mode perturb

echo "===== [2/4] LIBERO-Pro env + 5 suites ====="
LIBERO_SOURCE_PATH=/home/sunlids/whl/LIBERO-PRO \
LIBERO_CONFIG_PATH="${OFT_ROOT}/experiments/robot/libero/libero_pro_config" \
PYTHONPATH="/home/sunlids/whl/LIBERO-PRO:${OFT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
conda run --no-capture-output -n univla_libero_pro \
  python experiments/robot/libero/smoke_test_libero_eval.py --mode pro

if [[ "${WITH_POLICY}" != "1" ]]; then
  echo "Skipping policy smoke (WITH_POLICY=${WITH_POLICY})"
  exit 0
fi

echo "===== [3/4] original LIBERO policy + camera perturb (1 action) ====="
LIBERO_SOURCE_PATH=/group/ycyang/jfwu/LIBERO \
LIBERO_CONFIG_PATH="${OFT_ROOT}/experiments/robot/libero/libero_config" \
PYTHONPATH="/group/ycyang/jfwu/LIBERO:${OFT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
conda run --no-capture-output -n univla_libero \
  python experiments/robot/libero/smoke_test_libero_eval.py \
    --mode perturb-policy --ckpt "${CKPT}"

echo "===== [4/4] LIBERO-Pro policy + 5 suites (1 action each) ====="
LIBERO_SOURCE_PATH=/home/sunlids/whl/LIBERO-PRO \
LIBERO_CONFIG_PATH="${OFT_ROOT}/experiments/robot/libero/libero_pro_config" \
PYTHONPATH="/home/sunlids/whl/LIBERO-PRO:${OFT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
conda run --no-capture-output -n univla_libero_pro \
  python experiments/robot/libero/smoke_test_libero_eval.py \
    --mode pro-policy --ckpt "${CKPT}"

echo "===== smoke test passed ====="
