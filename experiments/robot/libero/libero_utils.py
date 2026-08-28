"""Utils for evaluating policies in LIBERO simulation environments."""

import math
import os
import re
from typing import Optional, Tuple

import imageio
import numpy as np
import tensorflow as tf
from PIL import Image
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv

from experiments.robot.robot_utils import (
    DATE,
    DATE_TIME,
)


def _read_bddl_language(bddl_path: str, fallback: str) -> str:
    """Prefer the instruction stored in BDDL so LIBERO-Pro language/task edits are used."""
    try:
        text = open(bddl_path, encoding="utf-8").read()
    except OSError:
        return fallback
    match = re.search(r"\(:language\s+(.+?)\)", text, flags=re.DOTALL)
    if not match:
        return fallback
    language = " ".join(match.group(1).split())
    return language or fallback


def get_libero_env(task, model_family, resolution=256):
    """Initializes and returns the LIBERO environment, along with the task description."""
    task_bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    task_description = _read_bddl_language(task_bddl_file, task.language)
    env_args = {"bddl_file_name": task_bddl_file, "camera_heights": resolution, "camera_widths": resolution}
    env = OffScreenRenderEnv(**env_args)
    env.seed(0)  # IMPORTANT: seed seems to affect object positions even when using fixed initial state
    return env, task_description


def get_libero_dummy_action(model_family: str):
    """Get dummy/no-op action, used to roll out the simulation while the robot does nothing."""
    return [0, 0, 0, 0, 0, 0, -1]


def get_libero_image(obs):
    """Extracts third-person image from observations and preprocesses it."""
    img = obs["agentview_image"]
    img = img[::-1, ::-1]  # IMPORTANT: rotate 180 degrees to match train preprocessing
    return img


def get_libero_wrist_image(obs):
    """Extracts wrist camera image from observations and preprocesses it."""
    img = obs["robot0_eye_in_hand_image"]
    img = img[::-1, ::-1]  # IMPORTANT: rotate 180 degrees to match train preprocessing
    return img


def apply_image_perturbation(img: np.ndarray, perturbation: str, rng: np.random.Generator) -> np.ndarray:
    """Apply an image-space perturbation to the policy input image."""
    perturbation = perturbation.lower()
    if perturbation in ("clean", "none", ""):
        return img

    height, width = img.shape[:2]
    pil_img = Image.fromarray(img)

    if perturbation.startswith("shift-"):
        max_shift = int(perturbation.split("-", 1)[1])
        dx = int(rng.integers(-max_shift, max_shift + 1))
        dy = int(rng.integers(-max_shift, max_shift + 1))
        shifted = Image.new("RGB", (width, height), tuple(int(x) for x in img.mean(axis=(0, 1))))
        shifted.paste(pil_img, (dx, dy))
        return np.array(shifted)

    if perturbation == "crop-0.8":
        scale = float(rng.uniform(0.8, 1.0))
        crop_h = max(1, int(round(height * scale)))
        crop_w = max(1, int(round(width * scale)))
        top = int(rng.integers(0, height - crop_h + 1))
        left = int(rng.integers(0, width - crop_w + 1))
        cropped = pil_img.crop((left, top, left + crop_w, top + crop_h))
        return np.array(cropped.resize((width, height), Image.Resampling.BILINEAR))

    if perturbation == "rotate-10":
        angle = float(rng.uniform(-10.0, 10.0))
        fill = tuple(int(x) for x in img.mean(axis=(0, 1)))
        return np.array(pil_img.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=fill))

    if perturbation == "perspective-0.2":
        return np.array(_random_perspective(pil_img, distortion=0.2, rng=rng))

    if perturbation == "occlusion":
        erased = img.copy()
        erase_h = int(round(height * rng.uniform(0.15, 0.35)))
        erase_w = int(round(width * rng.uniform(0.15, 0.35)))
        top = int(rng.integers(0, height - erase_h + 1))
        left = int(rng.integers(0, width - erase_w + 1))
        erased[top : top + erase_h, left : left + erase_w] = img.mean(axis=(0, 1)).astype(np.uint8)
        return erased

    raise ValueError(f"Unknown image perturbation: {perturbation}")


def _random_perspective(pil_img: Image.Image, distortion: float, rng: np.random.Generator) -> Image.Image:
    width, height = pil_img.size
    max_dx = distortion * width
    max_dy = distortion * height
    src = np.array([(0, 0), (width, 0), (width, height), (0, height)], dtype=np.float32)
    dst = src + np.array(
        [
            [rng.uniform(0, max_dx), rng.uniform(0, max_dy)],
            [rng.uniform(-max_dx, 0), rng.uniform(0, max_dy)],
            [rng.uniform(-max_dx, 0), rng.uniform(-max_dy, 0)],
            [rng.uniform(0, max_dx), rng.uniform(-max_dy, 0)],
        ],
        dtype=np.float32,
    )
    coeffs = _find_perspective_coeffs(dst, src)
    fill = tuple(int(x) for x in np.array(pil_img).mean(axis=(0, 1)))
    return pil_img.transform(
        (width, height),
        Image.Transform.PERSPECTIVE,
        coeffs,
        Image.Resampling.BILINEAR,
        fillcolor=fill,
    )


def _find_perspective_coeffs(src: np.ndarray, dst: np.ndarray) -> Tuple[float, ...]:
    matrix = []
    target = []
    for (x, y), (u, v) in zip(src, dst):
        matrix.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        matrix.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        target.extend([u, v])
    coeffs = np.linalg.solve(np.asarray(matrix), np.asarray(target))
    return tuple(float(c) for c in coeffs)


def get_camera_pose(env, camera_name: str = "agentview") -> Tuple[np.ndarray, np.ndarray]:
    cam_id = env.sim.model.camera_name2id(camera_name)
    return (
        np.array(env.sim.model.cam_pos[cam_id], dtype=np.float64).copy(),
        np.array(env.sim.model.cam_quat[cam_id], dtype=np.float64).copy(),
    )


def set_camera_pose(env, pos: np.ndarray, quat: np.ndarray, camera_name: str = "agentview") -> None:
    cam_id = env.sim.model.camera_name2id(camera_name)
    env.sim.model.cam_pos[cam_id] = np.asarray(pos, dtype=np.float64)
    env.sim.model.cam_quat[cam_id] = np.asarray(quat, dtype=np.float64)
    env.sim.forward()


def apply_camera_pose_perturbation(
    env,
    perturbation: str,
    rng: np.random.Generator,
    camera_name: str = "agentview",
    base_pose: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    trans_cm: float = 10.0,
    rot_deg: float = 5.0,
) -> None:
    """Perturb a fixed MuJoCo camera pose for one episode."""
    perturbation = perturbation.lower()
    if perturbation in ("clean", "none", ""):
        return

    cam_id = env.sim.model.camera_name2id(camera_name)
    if base_pose is None:
        base_pos = np.array(env.sim.model.cam_pos[cam_id], dtype=np.float64)
        base_quat = np.array(env.sim.model.cam_quat[cam_id], dtype=np.float64)
    else:
        base_pos, base_quat = base_pose
        env.sim.model.cam_pos[cam_id] = base_pos
        env.sim.model.cam_quat[cam_id] = base_quat

    trans_bound = 0.0
    rot_bound_deg = 0.0
    if perturbation.startswith("trans-") and perturbation.endswith("cm"):
        trans_bound = float(perturbation.removeprefix("trans-").removesuffix("cm")) / 100.0
    elif perturbation == "trans":
        trans_bound = float(trans_cm) / 100.0
    elif perturbation.startswith("rot-"):
        rot_bound_deg = float(perturbation.split("-", 1)[1])
    elif perturbation == "rot":
        rot_bound_deg = float(rot_deg)
    elif perturbation == "combo":
        trans_bound = float(trans_cm) / 100.0
        rot_bound_deg = float(rot_deg)
    else:
        raise ValueError(f"Unknown camera perturbation: {perturbation}")

    if trans_bound > 0:
        env.sim.model.cam_pos[cam_id] = base_pos + rng.uniform(-trans_bound, trans_bound, size=3)

    if rot_bound_deg > 0:
        euler = np.deg2rad(rng.uniform(-rot_bound_deg, rot_bound_deg, size=3))
        delta_quat = _euler_xyz_to_quat_wxyz(euler)
        env.sim.model.cam_quat[cam_id] = _quat_multiply_wxyz(base_quat, delta_quat)

    env.sim.forward()


def _euler_xyz_to_quat_wxyz(euler: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = euler
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float64,
    )


def _quat_multiply_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    quat = np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )
    return quat / np.linalg.norm(quat)


def save_rollout_video(rollout_images, idx, success, task_description, log_file=None):
    """Saves an MP4 replay of an episode."""
    rollout_dir = f"./rollouts/{DATE}"
    os.makedirs(rollout_dir, exist_ok=True)
    processed_task_description = task_description.lower().replace(" ", "_").replace("\n", "_").replace(".", "_")[:50]
    mp4_path = f"{rollout_dir}/{DATE_TIME}--openvla_oft--episode={idx}--success={success}--task={processed_task_description}.mp4"
    video_writer = imageio.get_writer(mp4_path, fps=30)
    for img in rollout_images:
        video_writer.append_data(img)
    video_writer.close()
    print(f"Saved rollout MP4 at path {mp4_path}")
    if log_file is not None:
        log_file.write(f"Saved rollout MP4 at path {mp4_path}\n")
    return mp4_path


def quat2axisangle(quat):
    """
    Copied from robosuite: https://github.com/ARISE-Initiative/robosuite/blob/eafb81f54ffc104f905ee48a16bb15f059176ad3/robosuite/utils/transform_utils.py#L490C1-L512C55

    Converts quaternion to axis-angle format.
    Returns a unit vector direction scaled by its angle in radians.

    Args:
        quat (np.array): (x,y,z,w) vec4 float angles

    Returns:
        np.array: (ax,ay,az) axis-angle exponential coordinates
    """
    # clip quaternion
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        # This is (close to) a zero degree rotation, immediately return
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den
