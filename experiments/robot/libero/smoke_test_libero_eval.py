"""Smoke-test original LIBERO camera perturbs and LIBERO-Pro suites on libero_10."""

from __future__ import annotations

import argparse
import math
import os
import sys
from types import SimpleNamespace

import numpy as np


PERTURBS = (
    ("trans-5cm", 5.0, 0.0),
    ("trans-10cm", 10.0, 0.0),
    ("rot-5", 0.0, 5.0),
    ("rot-10", 0.0, 10.0),
    ("combo", 5.0, 5.0),
)
PRO_SUITES = (
    "libero_10_swap",
    "libero_10_object",
    "libero_10_lan",
    "libero_10_task",
    "libero_10_env",
)


def log(msg: str) -> None:
    print(msg, flush=True)


def _assert_path(key: str) -> str:
    from libero.libero import get_libero_path

    path = get_libero_path(key)
    if not os.path.isdir(path):
        raise FileNotFoundError(f"LIBERO {key} path does not exist: {path}")
    return path


def _read_bddl_language(bddl_path: str, fallback: str) -> str:
    import re

    try:
        text = open(bddl_path, encoding="utf-8").read()
    except OSError:
        return fallback
    match = re.search(r"\(:language\s+(.+?)\)", text, flags=re.DOTALL)
    if not match:
        return fallback
    language = " ".join(match.group(1).split())
    return language or fallback


def _make_env(suite_name: str, task_id: int = 0):
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    log(f"creating env suite={suite_name} task_id={task_id}")
    task_suite = benchmark.get_benchmark_dict()[suite_name]()
    task = task_suite.get_task(task_id)
    bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    language = _read_bddl_language(bddl_file, task.language)
    env = OffScreenRenderEnv(bddl_file_name=bddl_file, camera_heights=256, camera_widths=256)
    env.seed(0)
    init_states = task_suite.get_task_init_states(task_id)
    env.reset()
    obs = env.set_init_state(init_states[0])
    log(f"env ready suite={suite_name} language={language!r}")
    return env, language, obs, init_states


def _get_libero_image(obs):
    return obs["agentview_image"][::-1, ::-1]


def _get_libero_wrist_image(obs):
    return obs["robot0_eye_in_hand_image"][::-1, ::-1]


def _get_camera_pose(env, camera_name: str = "agentview"):
    cam_id = env.sim.model.camera_name2id(camera_name)
    return (
        np.array(env.sim.model.cam_pos[cam_id], dtype=np.float64).copy(),
        np.array(env.sim.model.cam_quat[cam_id], dtype=np.float64).copy(),
    )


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


def _apply_camera_pose_perturbation(env, perturbation, rng, base_pose, trans_cm=10.0, rot_deg=5.0):
    perturbation = perturbation.lower()
    cam_id = env.sim.model.camera_name2id("agentview")
    base_pos, base_quat = base_pose
    env.sim.model.cam_pos[cam_id] = base_pos
    env.sim.model.cam_quat[cam_id] = base_quat

    trans_bound = 0.0
    rot_bound_deg = 0.0
    if perturbation.startswith("trans-") and perturbation.endswith("cm"):
        trans_bound = float(perturbation.removeprefix("trans-").removesuffix("cm")) / 100.0
    elif perturbation.startswith("rot-"):
        rot_bound_deg = float(perturbation.split("-", 1)[1])
    elif perturbation == "combo":
        trans_bound = float(trans_cm) / 100.0
        rot_bound_deg = float(rot_deg)
    else:
        raise ValueError(f"Unknown camera perturbation: {perturbation}")

    if trans_bound > 0:
        env.sim.model.cam_pos[cam_id] = base_pos + rng.uniform(-trans_bound, trans_bound, size=3)
    if rot_bound_deg > 0:
        euler = np.deg2rad(rng.uniform(-rot_bound_deg, rot_bound_deg, size=3))
        env.sim.model.cam_quat[cam_id] = _quat_multiply_wxyz(base_quat, _euler_xyz_to_quat_wxyz(euler))
    env.sim.forward()


def test_perturb_envs() -> None:
    log(f"LIBERO_CONFIG_PATH {os.environ.get('LIBERO_CONFIG_PATH')}")
    log(f"bddl_files {_assert_path('bddl_files')}")
    log(f"init_states {_assert_path('init_states')}")
    log(f"assets {_assert_path('assets')}")

    env, language, obs, init_states = _make_env("libero_10", task_id=0)
    log(f"task language: {language}")
    log(f"init_states shape: {tuple(init_states.shape)}")
    img = _get_libero_image(obs)
    wrist = _get_libero_wrist_image(obs)
    assert img.shape == (256, 256, 3), img.shape
    assert wrist.shape == (256, 256, 3), wrist.shape
    clean_pose = _get_camera_pose(env)
    log(f"clean camera pos: {np.round(clean_pose[0], 4)}")

    rng = np.random.default_rng(7)
    for name, trans_cm, rot_deg in PERTURBS:
        _apply_camera_pose_perturbation(env, name, rng, clean_pose, trans_cm=trans_cm, rot_deg=rot_deg)
        pos, quat = _get_camera_pose(env)
        delta_pos = np.linalg.norm(pos - clean_pose[0])
        delta_quat = np.linalg.norm(quat - clean_pose[1])
        obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
        img = _get_libero_image(obs)
        log(f"  {name:12s} dpos={delta_pos:.4f}m dquat={delta_quat:.4f} img={img.shape} mean={img.mean():.1f}")
        if name.startswith("trans") or name == "combo":
            assert delta_pos > 1e-4, f"{name} did not translate the camera"
        if name.startswith("rot") or name == "combo":
            assert delta_quat > 1e-6, f"{name} did not rotate the camera"
    env.close()
    log("perturb env smoke OK")


def test_pro_envs() -> None:
    from libero.libero import get_libero_path

    log(f"LIBERO_CONFIG_PATH {os.environ.get('LIBERO_CONFIG_PATH')}")
    log(f"bddl_files {_assert_path('bddl_files')}")
    log(f"init_states {_assert_path('init_states')}")
    log(f"assets {_assert_path('assets')}")
    bddl_root = get_libero_path("bddl_files")

    langs = {}
    for suite_name in PRO_SUITES:
        suite_dir = os.path.join(bddl_root, suite_name)
        n_bddl = len([p for p in os.listdir(suite_dir) if p.endswith(".bddl")])
        env, language, obs, init_states = _make_env(suite_name, task_id=0)
        img = _get_libero_image(obs)
        wrist = _get_libero_wrist_image(obs)
        log(
            f"  {suite_name:18s} n_bddl={n_bddl} init={tuple(init_states.shape)} "
            f"img={img.shape} lang={language!r}"
        )
        assert n_bddl == 10, suite_name
        assert init_states.shape[0] >= 50, suite_name
        assert img.shape == (256, 256, 3), img.shape
        assert wrist.shape == (256, 256, 3), wrist.shape
        langs[suite_name] = language
        env.close()

    orig_lang = langs["libero_10_swap"]
    assert langs["libero_10_lan"] != orig_lang, "lan suite should rewrite the instruction"
    assert langs["libero_10_task"] != orig_lang, "task suite should change the goal"
    log("pro env smoke OK")


def _load_policy_stack():
    sys.path.append("../..")
    from experiments.robot.libero.libero_utils import quat2axisangle
    from experiments.robot.libero.run_libero_eval import initialize_model, process_action
    from experiments.robot.openvla_utils import resize_image_for_policy
    from experiments.robot.robot_utils import get_action, get_image_resize_size

    return SimpleNamespace(
        quat2axisangle=quat2axisangle,
        initialize_model=initialize_model,
        process_action=process_action,
        resize_image_for_policy=resize_image_for_policy,
        get_action=get_action,
        get_image_resize_size=get_image_resize_size,
    )


def _policy_cfg(ckpt: str, suite_name: str, camera_perturbation: str = "clean"):
    return SimpleNamespace(
        model_family="openvla",
        pretrained_checkpoint=ckpt,
        use_l1_regression=True,
        use_diffusion=False,
        num_diffusion_steps_train=50,
        num_diffusion_steps_inference=50,
        use_film=False,
        num_images_in_input=2,
        use_proprio=True,
        center_crop=True,
        num_open_loop_steps=8,
        lora_rank=32,
        unnorm_key="libero_10_no_noops",
        load_in_8bit=False,
        load_in_4bit=False,
        task_suite_name=suite_name,
        camera_perturbation=camera_perturbation,
        camera_trans_cm=5.0,
        camera_rot_deg=5.0,
        image_perturbation="clean",
        perturb_wrist_image=False,
    )


def _query_one_action(stack, cfg, env, obs, language, model, action_head, proprio_projector, processor, resize_size):
    observation = {
        "full_image": stack.resize_image_for_policy(_get_libero_image(obs), resize_size),
        "wrist_image": stack.resize_image_for_policy(_get_libero_wrist_image(obs), resize_size),
        "state": np.concatenate(
            (
                obs["robot0_eef_pos"],
                stack.quat2axisangle(obs["robot0_eef_quat"]),
                obs["robot0_gripper_qpos"],
            )
        ),
    }
    actions = stack.get_action(
        cfg,
        model,
        observation,
        language,
        processor=processor,
        action_head=action_head,
        proprio_projector=proprio_projector,
        noisy_action_projector=None,
        use_film=False,
    )
    action = stack.process_action(actions[0], "openvla")
    obs, reward, done, info = env.step(action.tolist())
    return action, done, obs


def test_perturb_policy(ckpt: str) -> None:
    stack = _load_policy_stack()
    cfg = _policy_cfg(ckpt, "libero_10", camera_perturbation="trans-5cm")
    log(f"loading OpenVLA-OFT from {ckpt}")
    model, action_head, proprio_projector, _, processor = stack.initialize_model(cfg)
    resize_size = stack.get_image_resize_size(cfg)
    env, language, obs, _ = _make_env("libero_10", task_id=0)
    rng = np.random.default_rng(7)
    _apply_camera_pose_perturbation(env, "trans-5cm", rng, _get_camera_pose(env), trans_cm=5.0, rot_deg=0.0)
    obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
    action, done, obs = _query_one_action(
        stack, cfg, env, obs, language, model, action_head, proprio_projector, processor, resize_size
    )
    log(f"perturb policy action: {np.round(np.asarray(action, dtype=float), 4)} done={done}")
    assert np.asarray(action).shape[-1] == 7
    env.close()
    log("perturb policy smoke OK")


def test_pro_policy(ckpt: str) -> None:
    stack = _load_policy_stack()
    cfg = _policy_cfg(ckpt, "libero_10_lan")
    log(f"loading OpenVLA-OFT from {ckpt}")
    model, action_head, proprio_projector, _, processor = stack.initialize_model(cfg)
    resize_size = stack.get_image_resize_size(cfg)
    for suite_name in PRO_SUITES:
        cfg.task_suite_name = suite_name
        env, language, obs, _ = _make_env(suite_name, task_id=0)
        action, done, obs = _query_one_action(
            stack, cfg, env, obs, language, model, action_head, proprio_projector, processor, resize_size
        )
        log(
            f"  {suite_name:18s} action={np.round(np.asarray(action, dtype=float), 3)} "
            f"done={done} lang={language!r}"
        )
        assert np.asarray(action).shape[-1] == 7
        env.close()
    log("pro policy smoke OK")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["perturb", "pro", "perturb-policy", "pro-policy"])
    parser.add_argument("--ckpt", default="/group/ycyang/whl/openvla-oft/openvla-7b-oft-finetuned-libero-10")
    args = parser.parse_args()

    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    log(f"mode={args.mode} MUJOCO_GL={os.environ.get('MUJOCO_GL')} CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")

    if args.mode == "perturb":
        test_perturb_envs()
    elif args.mode == "pro":
        test_pro_envs()
    elif args.mode == "perturb-policy":
        test_perturb_policy(args.ckpt)
    elif args.mode == "pro-policy":
        test_pro_policy(args.ckpt)


if __name__ == "__main__":
    main()
