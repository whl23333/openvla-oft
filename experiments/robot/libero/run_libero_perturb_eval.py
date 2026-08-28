"""
Evaluate official OpenVLA-OFT on LIBERO with UniVLA-style camera and image perturbations.

This is not the UniVLA latent-action path. The checkpoint must be OpenVLA-OFT:
dual-view images, proprio, and an L1 (or diffusion) action head.
"""

import os
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import draccus
import numpy as np
import tqdm
from libero.libero import benchmark

import wandb

sys.path.append("../..")
from experiments.robot.libero.libero_utils import (
    apply_camera_pose_perturbation,
    apply_image_perturbation,
    get_camera_pose,
    get_libero_dummy_action,
    get_libero_env,
    get_libero_image,
    get_libero_wrist_image,
    quat2axisangle,
    save_rollout_video,
)
from experiments.robot.libero.run_libero_eval import (
    NUM_ACTIONS_CHUNK,
    TaskSuite,
    check_unnorm_key,
    get_task_max_steps,
    initialize_model,
    load_initial_states,
    log_message,
    process_action,
    validate_config,
)
from experiments.robot.openvla_utils import resize_image_for_policy
from experiments.robot.robot_utils import (
    DATE_TIME,
    get_action,
    get_image_resize_size,
    set_seed_everywhere,
)


@dataclass
class GenerateConfig:
    # fmt: off

    #################################################################################################################
    # Model-specific parameters (OpenVLA-OFT)
    #################################################################################################################
    model_family: str = "openvla"
    pretrained_checkpoint: Union[str, Path] = "/data/share/prismatic_vlms/openvla-7b-finetuned-libero-10"

    use_l1_regression: bool = True
    use_diffusion: bool = False
    num_diffusion_steps_train: int = 50
    num_diffusion_steps_inference: int = 50
    use_film: bool = False
    num_images_in_input: int = 2
    use_proprio: bool = True

    center_crop: bool = True
    num_open_loop_steps: int = 8

    lora_rank: int = 32
    unnorm_key: Union[str, Path] = "libero_10_no_noops"

    load_in_8bit: bool = False
    load_in_4bit: bool = False

    #################################################################################################################
    # LIBERO environment-specific parameters
    #################################################################################################################
    task_suite_name: str = TaskSuite.LIBERO_10
    num_steps_wait: int = 10
    num_trials_per_task: int = 50
    initial_states_path: str = "DEFAULT"
    env_img_res: int = 256
    task_ids: Optional[str] = None

    #################################################################################################################
    # Camera / image perturbations (same names as UniVLA run_libero_eval.py)
    #################################################################################################################
    image_perturbation: str = "clean"                # clean, shift-8, shift-16, crop-0.8, rotate-10, perspective-0.2, occlusion
    camera_perturbation: str = "clean"               # clean, trans, rot, combo, trans-10cm, rot-5, rot-10
    camera_trans_cm: float = 10.0                    # Max xyz translation in cm for camera_perturbation=trans/combo
    camera_rot_deg: float = 5.0                      # Max roll/pitch/yaw rotation in degrees for camera_perturbation=rot/combo
    perturb_wrist_image: bool = False                # If True, also apply image_perturbation to the wrist view

    #################################################################################################################
    # Utils
    #################################################################################################################
    run_id_note: Optional[str] = None
    local_log_dir: str = "./experiments/logs/libero_perturb"
    save_video: bool = False

    use_wandb: bool = False
    wandb_entity: str = "your-wandb-entity"
    wandb_project: str = "your-wandb-project"

    seed: int = 7

    # fmt: on


def parse_task_ids(task_ids: Optional[str], num_tasks: int) -> list:
    if task_ids is None:
        return list(range(num_tasks))
    if "-" in task_ids:
        start, end = map(int, task_ids.split("-"))
        return list(range(start, end + 1))
    return [int(x) for x in task_ids.split(",")]


def setup_logging(cfg: GenerateConfig):
    run_id = f"EVAL-OFT-{cfg.task_suite_name}-{cfg.model_family}-{DATE_TIME}"
    if cfg.run_id_note is not None:
        run_id += f"--{cfg.run_id_note}"
    if cfg.image_perturbation not in ("clean", "none", ""):
        run_id += f"--image-{cfg.image_perturbation}"
    if cfg.perturb_wrist_image and cfg.image_perturbation not in ("clean", "none", ""):
        run_id += "-wrist"
    if cfg.camera_perturbation not in ("clean", "none", ""):
        run_id += f"--camera-{cfg.camera_perturbation}"
        if cfg.camera_perturbation in ("trans", "combo"):
            run_id += f"-t{cfg.camera_trans_cm:g}cm"
        if cfg.camera_perturbation in ("rot", "combo"):
            run_id += f"-r{cfg.camera_rot_deg:g}deg"

    os.makedirs(cfg.local_log_dir, exist_ok=True)
    local_log_filepath = os.path.join(cfg.local_log_dir, run_id + ".txt")
    log_file = open(local_log_filepath, "w")
    log_message(f"Logging to local log file: {local_log_filepath}", log_file)

    if cfg.use_wandb:
        wandb.init(
            entity=cfg.wandb_entity,
            project=cfg.wandb_project,
            name=run_id,
        )

    return log_file, local_log_filepath, run_id


def prepare_observation(obs, resize_size, cfg: GenerateConfig, rng: np.random.Generator):
    img = get_libero_image(obs)
    wrist_img = get_libero_wrist_image(obs)

    img_resized = resize_image_for_policy(img, resize_size)
    wrist_img_resized = resize_image_for_policy(wrist_img, resize_size)

    img_resized = apply_image_perturbation(img_resized, cfg.image_perturbation, rng)
    if cfg.perturb_wrist_image:
        wrist_img_resized = apply_image_perturbation(wrist_img_resized, cfg.image_perturbation, rng)

    observation = {
        "full_image": img_resized,
        "wrist_image": wrist_img_resized,
        "state": np.concatenate(
            (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
        ),
    }
    return observation, img_resized


def run_episode(
    cfg: GenerateConfig,
    env,
    task_description: str,
    model,
    resize_size,
    processor=None,
    action_head=None,
    proprio_projector=None,
    noisy_action_projector=None,
    initial_state=None,
    clean_camera_pose=None,
    episode_rng=None,
    log_file=None,
):
    env.reset()
    apply_camera_pose_perturbation(
        env,
        cfg.camera_perturbation,
        episode_rng,
        base_pose=clean_camera_pose,
        trans_cm=cfg.camera_trans_cm,
        rot_deg=cfg.camera_rot_deg,
    )

    if initial_state is not None:
        obs = env.set_init_state(initial_state)
    else:
        obs = env.get_observation()

    if cfg.num_open_loop_steps != NUM_ACTIONS_CHUNK:
        print(
            f"WARNING: cfg.num_open_loop_steps ({cfg.num_open_loop_steps}) does not match "
            f"NUM_ACTIONS_CHUNK ({NUM_ACTIONS_CHUNK})."
        )
    action_queue = deque(maxlen=cfg.num_open_loop_steps)

    t = 0
    replay_images = []
    max_steps = get_task_max_steps(cfg.task_suite_name)

    success = False
    try:
        while t < max_steps + cfg.num_steps_wait:
            if t < cfg.num_steps_wait:
                obs, reward, done, info = env.step(get_libero_dummy_action(cfg.model_family))
                t += 1
                continue

            observation, img = prepare_observation(obs, resize_size, cfg, episode_rng)
            replay_images.append(img)

            if len(action_queue) == 0:
                actions = get_action(
                    cfg,
                    model,
                    observation,
                    task_description,
                    processor=processor,
                    action_head=action_head,
                    proprio_projector=proprio_projector,
                    noisy_action_projector=noisy_action_projector,
                    use_film=cfg.use_film,
                )
                action_queue.extend(actions)

            action = process_action(action_queue.popleft(), cfg.model_family)
            obs, reward, done, info = env.step(action.tolist())
            if done:
                success = True
                break
            t += 1

    except Exception as e:
        log_message(f"Episode error: {e}", log_file)

    return success, replay_images


def run_task(
    cfg: GenerateConfig,
    task_suite,
    task_id: int,
    model,
    resize_size,
    processor=None,
    action_head=None,
    proprio_projector=None,
    noisy_action_projector=None,
    total_episodes=0,
    total_successes=0,
    log_file=None,
):
    task = task_suite.get_task(task_id)
    initial_states, all_initial_states = load_initial_states(cfg, task_suite, task_id, log_file)
    env, task_description = get_libero_env(task, cfg.model_family, resolution=cfg.env_img_res)
    clean_camera_pose = get_camera_pose(env)

    task_episodes, task_successes = 0, 0
    for episode_idx in tqdm.tqdm(range(cfg.num_trials_per_task)):
        log_message(f"\nTask: {task_description}", log_file)

        if cfg.initial_states_path == "DEFAULT":
            initial_state = initial_states[episode_idx]
        else:
            initial_states_task_key = task_description.replace(" ", "_")
            episode_key = f"demo_{episode_idx}"
            if not all_initial_states[initial_states_task_key][episode_key]["success"]:
                log_message(f"Skipping task {task_id} episode {episode_idx} due to failed expert demo!", log_file)
                continue
            initial_state = np.array(all_initial_states[initial_states_task_key][episode_key]["initial_state"])

        log_message(f"Starting episode {task_episodes + 1}...", log_file)
        episode_rng = np.random.default_rng(cfg.seed * 1000003 + task_id * 1009 + episode_idx)

        success, replay_images = run_episode(
            cfg,
            env,
            task_description,
            model,
            resize_size,
            processor,
            action_head,
            proprio_projector,
            noisy_action_projector,
            initial_state,
            clean_camera_pose,
            episode_rng,
            log_file,
        )

        task_episodes += 1
        total_episodes += 1
        if success:
            task_successes += 1
            total_successes += 1

        if cfg.save_video:
            save_rollout_video(
                replay_images, total_episodes, success=success, task_description=task_description, log_file=log_file
            )

        log_message(f"Success: {success}", log_file)
        log_message(f"# episodes completed so far: {total_episodes}", log_file)
        log_message(f"# successes: {total_successes} ({total_successes / total_episodes * 100:.1f}%)", log_file)

    task_success_rate = float(task_successes) / float(task_episodes) if task_episodes > 0 else 0
    total_success_rate = float(total_successes) / float(total_episodes) if total_episodes > 0 else 0
    log_message(f"Current task success rate: {task_success_rate}", log_file)
    log_message(f"Current total success rate: {total_success_rate}", log_file)

    if cfg.use_wandb:
        wandb.log(
            {
                f"success_rate/{task_description}": task_success_rate,
                f"num_episodes/{task_description}": task_episodes,
            }
        )

    return total_episodes, total_successes


@draccus.wrap()
def eval_libero(cfg: GenerateConfig) -> float:
    validate_config(cfg)
    set_seed_everywhere(cfg.seed)

    model, action_head, proprio_projector, noisy_action_projector, processor = initialize_model(cfg)
    resize_size = get_image_resize_size(cfg)
    log_file, local_log_filepath, run_id = setup_logging(cfg)

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[cfg.task_suite_name]()
    task_ids = parse_task_ids(cfg.task_ids, task_suite.n_tasks)

    log_message(f"Task suite: {cfg.task_suite_name}", log_file)
    log_message(f"Checkpoint: {cfg.pretrained_checkpoint}", log_file)
    log_message(f"Image perturbation: {cfg.image_perturbation}", log_file)
    log_message(f"Perturb wrist image: {cfg.perturb_wrist_image}", log_file)
    log_message(f"Camera perturbation: {cfg.camera_perturbation}", log_file)
    log_message(f"Camera translation bound cm: {cfg.camera_trans_cm}", log_file)
    log_message(f"Camera rotation bound deg: {cfg.camera_rot_deg}", log_file)
    log_message(f"Task ids: {task_ids}", log_file)

    total_episodes, total_successes = 0, 0
    for task_id in tqdm.tqdm(task_ids):
        total_episodes, total_successes = run_task(
            cfg,
            task_suite,
            task_id,
            model,
            resize_size,
            processor,
            action_head,
            proprio_projector,
            noisy_action_projector,
            total_episodes,
            total_successes,
            log_file,
        )

    final_success_rate = float(total_successes) / float(total_episodes) if total_episodes > 0 else 0
    log_message("Final results:", log_file)
    log_message(f"Total episodes: {total_episodes}", log_file)
    log_message(f"Total successes: {total_successes}", log_file)
    log_message(f"Overall success rate: {final_success_rate:.4f} ({final_success_rate * 100:.1f}%)", log_file)

    if cfg.use_wandb:
        wandb.log(
            {
                "success_rate/total": final_success_rate,
                "num_episodes/total": total_episodes,
            }
        )
        wandb.save(local_log_filepath)

    if log_file:
        log_file.close()
    return final_success_rate


if __name__ == "__main__":
    eval_libero()
