#!/usr/bin/env bash
# Run this on the destination machine (Cygwin / Git Bash), not on the training server.
# Pulls only the LoRA-eval files for the 20k / 22k / 24k drawer OFT checkpoints.
#
# Usage:
#   bash rsync_drawer_oft_lora_ckpts.sh
#   DEST=/cygdrive/e/openvla-oft bash rsync_drawer_oft_lora_ckpts.sh

set -euo pipefail

REMOTE="${REMOTE:-sunlids@10.64.83.18}"
REMOTE_ROOT="${REMOTE_ROOT:-/group/ycyang/whl/aloha_drawer_oft_singleview}"
DEST="${DEST:-/cygdrive/e/openvla-oft}"
RUN_ID="openvla-7b+aloha_drawer_65_demos+b8+lr-0.0005+lora-r32+dropout-0.0--image_aug--drawer_cam_high_no_proprio"
STEPS=(20000 22000 24000)

mkdir -p "${DEST}"

for step in "${STEPS[@]}"; do
  name="${RUN_ID}--${step}_chkpt"
  echo "===== rsync ${name} ====="
  rsync -avhP --partial \
    --exclude 'model-*.safetensors' \
    --exclude 'model.safetensors.index.json' \
    "${REMOTE}:${REMOTE_ROOT}/${name}/" \
    "${DEST}/${name}/"
done

echo
echo "Done. Copied LoRA + action_head + processor/stats (no merged 14GB shards) to:"
echo "  ${DEST}"
ls -ld "${DEST}/${RUN_ID}"--*_chkpt
