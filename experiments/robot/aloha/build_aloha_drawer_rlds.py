#!/usr/bin/env python
"""Build the ALOHA drawer TFDS/RLDS dataset used by OpenVLA-OFT."""

import os
import sys
from pathlib import Path

# Conversion is CPU-only; hide GPUs before TensorFlow is imported.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

ROOT = Path(__file__).resolve().parent / "rlds"
sys.path.insert(0, str(ROOT))

os.environ.setdefault("DRAWER_HDF5_DIR", "/group/ycyang/whl/drawer")
DATA_DIR = os.environ.get("RLDS_DATA_DIR", "/group/ycyang/whl/rlds")

from aloha_drawer_65_demos.aloha_drawer_65_demos_dataset_builder import aloha_drawer_65_demos


def main() -> None:
    builder = aloha_drawer_65_demos(data_dir=DATA_DIR)
    builder.download_and_prepare()
    print(f"Prepared {builder.info.name} at {builder.data_dir}")
    print(builder.info)


if __name__ == "__main__":
    main()
