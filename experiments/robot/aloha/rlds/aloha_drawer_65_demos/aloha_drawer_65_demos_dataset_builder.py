"""RLDS/TFDS builder for the ALOHA drawer task (cam_high only)."""

from __future__ import annotations

import glob
import os
import random
from typing import Any, Dict, Iterator, List, Tuple

import h5py
import numpy as np
import tensorflow_datasets as tfds
from PIL import Image


LANGUAGE = (
    "Open the drawer, pick up the blue cube, put it into the drawer, then close the drawer"
)
IMAGE_SIZE = 256
DEFAULT_DATA_DIR = "/group/ycyang/whl/drawer"


class aloha_drawer_65_demos(tfds.core.GeneratorBasedBuilder):
    """TFDS name must stay `aloha_drawer_65_demos` so OFT constants detect ALOHA."""

    VERSION = tfds.core.Version("1.0.0")
    RELEASE_NOTES = {"1.0.0": "Single-view cam_high drawer demonstrations."}

    def _info(self) -> tfds.core.DatasetInfo:
        return tfds.core.DatasetInfo(
            builder=self,
            description="ALOHA drawer task with cam_high RGB and 14-D absolute joint actions.",
            features=tfds.features.FeaturesDict(
                {
                    "steps": tfds.features.Dataset(
                        {
                            "observation": tfds.features.FeaturesDict(
                                {
                                    "image": tfds.features.Image(
                                        shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
                                        dtype=np.uint8,
                                        encoding_format="jpeg",
                                    ),
                                    "state": tfds.features.Tensor(shape=(14,), dtype=np.float32),
                                }
                            ),
                            "action": tfds.features.Tensor(shape=(14,), dtype=np.float32),
                            "discount": tfds.features.Scalar(dtype=np.float32),
                            "reward": tfds.features.Scalar(dtype=np.float32),
                            "is_first": tfds.features.Scalar(dtype=np.bool_),
                            "is_last": tfds.features.Scalar(dtype=np.bool_),
                            "is_terminal": tfds.features.Scalar(dtype=np.bool_),
                            "language_instruction": tfds.features.Text(),
                        }
                    ),
                    "episode_metadata": tfds.features.FeaturesDict(
                        {
                            "file_path": tfds.features.Text(),
                        }
                    ),
                }
            ),
        )

    def _split_generators(self, dl_manager: tfds.download.DownloadManager):
        data_dir = os.environ.get("DRAWER_HDF5_DIR", DEFAULT_DATA_DIR)
        paths = sorted(glob.glob(os.path.join(data_dir, "episode_*.hdf5")))
        if not paths:
            raise FileNotFoundError(f"No episode_*.hdf5 files under {data_dir}")

        rng = random.Random(7)
        shuffled = list(paths)
        rng.shuffle(shuffled)
        num_val = max(1, int(round(len(shuffled) * 0.1)))
        val_paths = shuffled[:num_val]
        train_paths = shuffled[num_val:]
        print(f"ALOHA drawer RLDS split: {len(train_paths)} train / {len(val_paths)} val")
        return {
            "train": self._generate_examples(train_paths),
            "val": self._generate_examples(val_paths),
        }

    def _generate_examples(self, paths: List[str]) -> Iterator[Tuple[str, Dict[str, Any]]]:
        for path in paths:
            with h5py.File(path, "r") as root:
                qpos = np.asarray(root["/observations/qpos"][()], dtype=np.float32)
                action = np.asarray(root["/action"][()], dtype=np.float32)
                images = root["/observations/images/cam_high"][()]

            episode_len = int(action.shape[0])
            steps = []
            for t in range(episode_len):
                image = Image.fromarray(np.asarray(images[t], dtype=np.uint8)).convert("RGB")
                image = image.resize((IMAGE_SIZE, IMAGE_SIZE), resample=Image.BICUBIC)
                is_last = t == episode_len - 1
                steps.append(
                    {
                        "observation": {
                            "image": np.asarray(image, dtype=np.uint8),
                            "state": qpos[t],
                        },
                        "action": action[t],
                        "discount": np.float32(1.0),
                        "reward": np.float32(1.0 if is_last else 0.0),
                        "is_first": t == 0,
                        "is_last": is_last,
                        "is_terminal": is_last,
                        "language_instruction": LANGUAGE,
                    }
                )
            yield os.path.basename(path), {
                "steps": steps,
                "episode_metadata": {"file_path": path},
            }
