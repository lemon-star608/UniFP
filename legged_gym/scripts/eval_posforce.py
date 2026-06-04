import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from datetime import datetime

unitree_rl_gym_path = os.path.abspath(__file__ + "../../../../")
sys.path.append(unitree_rl_gym_path)

import isaacgym  # noqa: F401
from isaacgym import gymapi, gymutil

import numpy as np
import torch

from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs import *  # noqa: F401,F403
from legged_gym.b2_gym_learn.ppo_cse_pf.on_policy_runner import OnPolicyRunner
from legged_gym.utils import get_load_path, task_registry
from legged_gym.utils.helpers import class_to_dict, parse_sim_params, set_seed, update_cfg_from_args


def get_eval_args():
    custom_parameters = [
        {"name": "--task", "type": str, "default": "go2arm_pos_force", "help": "Task name to evaluate."},
        {"name": "--experiment_name", "type": str, "help": "Experiment/log directory name."},
        {"name": "--load_run", "type": str, "help": "Run directory to load. Defaults to latest run."},
        {"name": "--checkpoint", "type": int, "help": "Checkpoint number. Defaults to latest model."},
        {"name": "--num_envs", "type": int, "default": 256, "help": "Parallel environments used for evaluation."},
        {"name": "--episodes", "type": int, "default": 1024, "help": "Number of completed episodes to collect."},
        {"name": "--max_steps", "type": int, "default": -1, "help": "Maximum policy steps. -1 uses episode_length * ceil(episodes / num_envs)."},
        {"name": "--rl_device", "type": str, "default": "cuda:0", "help": "Policy device."},
        {"name": "--seed", "type": int, "default": 1, "help": "Evaluation seed."},
        {"name": "--flat_terrain", "action": "store_true", "default": False, "help": "Evaluate on flat terrain."},
        {"name": "--keep_domain_rand", "action": "store_true", "default": False, "help": "Keep training-time domain randomization enabled."},
        {"name": "--enable_pushes", "action": "store_true", "default": False, "help": "Enable configured random pushes during evaluation."},
        {"name": "--out_dir", "type": str, "default": "logs/eval", "help": "Directory for eval JSON/CSV outputs."},
        {"name": "--out_prefix", "type": str, "default": "", "help": "Optional output filename prefix."},
    ]
    args = gymutil.parse_arguments(description="Evaluate UniFP position-force policy", custom_parameters=custom_parameters)
    args.headless = True
    args.resume = True
    args.horovod = False
    args.run_name = None
    args.max_iterations = None
    args.observe_gait_commands = False
    args.sim_device_id = args.compute_device_id
    args.sim_device = args.sim_device_type
    if args.sim_device == "cuda":
        args.sim_device += f":{args.sim_device_id}"
    return args


def configure_eval_env(env_cfg, args):
    env_cfg.env.num_envs = args.num_envs
    env_cfg.env.test = False
    env_cfg.env.teleop_mode = False
    env_cfg.terrain.curriculum = False
    env_cfg.terrain.num_rows = min(env_cfg.terrain.num_rows, 5)
    env_cfg.terrain.num_cols = min(env_cfg.terrain.num_cols, 5)
    env_cfg.noise.add_noise = False

    if args.flat_terrain:
        env_cfg.terrain.height = [0.0, 0.0]

    if not args.keep_domain_rand:
        env_cfg.domain_rand.randomize_friction = False
        env_cfg.domain_rand.randomize_base_mass = False
        env_cfg.domain_rand.randomize_leg_mass = False
        env_cfg.domain_rand.randomize_gripper_mass = False
        env_cfg.domain_rand.randomize_motor = False
        env_cfg.domain_rand.randomize_base_com = False

    env_cfg.domain_rand.push_robots = args.enable_pushes
    return env_cfg


def make_eval_env(args):
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    env_cfg = configure_eval_env(env_cfg, args)
    env_cfg, train_cfg = update_cfg_from_args(env_cfg, train_cfg, args)
    set_seed(train_cfg.seed)

    sim_params = {"sim": class_to_dict(env_cfg.sim)}
    sim_params = parse_sim_params(args, sim_params)
    task_class = task_registry.get_task_class(args.task)
    env = task_class(
        cfg=env_cfg,
        sim_params=sim_params,
        physics_engine=args.physics_engine,
        sim_device=args.sim_device,
        headless=True,
    )
    return env, env_cfg, train_cfg


def load_policy(env, train_cfg, args):
    train_cfg_dict = class_to_dict(train_cfg)
    runner = OnPolicyRunner(env, train_cfg_dict, log_dir=None, device=args.rl_device)
    log_root = os.path.join(LEGGED_GYM_ROOT_DIR, "logs", train_cfg.runner.experiment_name)
    load_run = train_cfg.runner.load_run
    checkpoint = train_cfg.runner.checkpoint
    load_path = get_load_path(log_root, load_run=load_run, checkpoint=checkpoint)
    print(f"Loading model from: {load_path}")
    runner.load(load_path, load_optimizer=False)
    return runner.get_inference_policy(device=env.device), load_path


def to_numpy(tensor):
    return tensor.detach().cpu().numpy()


class MetricAccumulator:
    def __init__(self, num_envs, device):
        self.num_envs = num_envs
        self.device = device
        self.step_sums = defaultdict(float)
        self.step_counts = defaultdict(int)
        self.episode_sums = defaultdict(list)
        self.completed_lengths = []
        self.completed_rewards = []
        self.completed_timeouts = []
        self.completed_falls = []
        self._reward_sum = torch.zeros(num_envs, device=device)

    def update_step_metrics(self, env, rewards, policy_info):
        self._reward_sum += rewards
        cmd = env.commands
        base_lin_vel = env.base_lin_vel
        base_ang_vel = env.base_ang_vel
        ee_pos_error = torch.norm(env.ee_pos - env.curr_ee_goal_cart_world, dim=1)
        ee_force_error = torch.abs(env.forces_local[:, env.gripper_idx, :3] - cmd[:, 9:12])
        base_force_error = torch.abs(env.forces_local[:, env.robot_base_idx, :3] - cmd[:, 12:15])
        action_rate = torch.norm(env.actions - env.last_actions, dim=1)
        torque_abs = torch.mean(torch.abs(env.torques), dim=1)
        torque_usage = torch.mean(torch.abs(env.torques) / (env.torque_limits + 1e-6), dim=1)
        torque_sat = torch.mean((torch.abs(env.torques) > 0.95 * env.torque_limits).float(), dim=1)
        roll_pitch_abs = torch.abs(env.base_euler_xyz[:, :2])

        metrics = {
            "lin_vel_x_mae": torch.abs(base_lin_vel[:, 0] - cmd[:, 0]),
            "lin_vel_y_mae": torch.abs(base_lin_vel[:, 1] - cmd[:, 1]),
            "yaw_rate_mae": torch.abs(base_ang_vel[:, 2] - cmd[:, 2]),
            "ee_pos_error_mean": ee_pos_error,
            "ee_pos_success_5cm": (ee_pos_error < 0.05).float(),
            "ee_pos_success_10cm": (ee_pos_error < 0.10).float(),
            "ee_force_x_mae": ee_force_error[:, 0],
            "ee_force_y_mae": ee_force_error[:, 1],
            "ee_force_z_mae": ee_force_error[:, 2],
            "ee_force_mae": torch.mean(ee_force_error, dim=1),
            "base_force_mae": torch.mean(base_force_error, dim=1),
            "action_rate_mean": action_rate,
            "torque_abs_mean": torque_abs,
            "torque_usage_mean": torque_usage,
            "torque_saturation_rate": torque_sat,
            "roll_abs_mean": roll_pitch_abs[:, 0],
            "pitch_abs_mean": roll_pitch_abs[:, 1],
        }

        if policy_info and "latents" in policy_info:
            latents = torch.as_tensor(policy_info["latents"], device=self.device, dtype=torch.float)
            obs_pred = torch.cat(
                (
                    env.base_lin_vel * env.obs_scales.lin_vel,
                    env.ee_pos_sphe_arm[:, 0:1] * env.obs_scales.ee_sphe_radius_cmd,
                    env.ee_pos_sphe_arm[:, 1:2] * env.obs_scales.ee_sphe_pitch_cmd,
                    env.ee_pos_sphe_arm[:, 2:3] * env.obs_scales.ee_sphe_yaw_cmd,
                    env.forces_local[:, env.gripper_idx] * env.obs_scales.ee_force,
                    env.forces_local[:, env.robot_base_idx] * env.obs_scales.base_force,
                ),
                dim=-1,
            )
            latent_error = torch.abs(latents - obs_pred)
            metrics.update(
                {
                    "latent_mae": torch.mean(latent_error, dim=1),
                    "latent_base_vel_mae": torch.mean(latent_error[:, 0:3], dim=1),
                    "latent_ee_pos_mae": torch.mean(latent_error[:, 3:6], dim=1),
                    "latent_ee_force_mae": torch.mean(latent_error[:, 6:9], dim=1),
                    "latent_base_force_mae": torch.mean(latent_error[:, 9:12], dim=1),
                }
            )

        for name, values in metrics.items():
            self.step_sums[name] += values.sum().item()
            self.step_counts[name] += values.numel()

    def update_done_metrics(self, env, done_ids):
        if done_ids.numel() == 0:
            return
        lengths = env.episode_length_buf[done_ids].detach().clone()
        timeouts = env.time_out_buf[done_ids].detach().clone()
        rewards = self._reward_sum[done_ids].detach().clone()
        falls = ~timeouts

        self.completed_lengths.extend(to_numpy(lengths).tolist())
        self.completed_rewards.extend(to_numpy(rewards).tolist())
        self.completed_timeouts.extend(to_numpy(timeouts.float()).tolist())
        self.completed_falls.extend(to_numpy(falls.float()).tolist())
        self._reward_sum[done_ids] = 0.0

        for key, values in env.episode_sums.items():
            self.episode_sums[key].extend(to_numpy(values[done_ids]).tolist())

    def summary(self, env, steps, completed_target):
        completed = len(self.completed_lengths)
        max_episode_steps = float(env.max_episode_length)
        results = {
            "steps": steps,
            "target_episodes": completed_target,
            "completed_episodes": completed,
            "max_episode_steps": max_episode_steps,
            "max_episode_seconds": float(env.max_episode_length_s),
        }
        if completed:
            lengths = np.asarray(self.completed_lengths, dtype=np.float64)
            rewards = np.asarray(self.completed_rewards, dtype=np.float64)
            timeouts = np.asarray(self.completed_timeouts, dtype=np.float64)
            falls = np.asarray(self.completed_falls, dtype=np.float64)
            results.update(
                {
                    "mean_episode_length_steps": float(np.mean(lengths)),
                    "mean_episode_length_seconds": float(np.mean(lengths) * env.dt),
                    "survival_rate": float(np.mean(timeouts)),
                    "fall_rate": float(np.mean(falls)),
                    "mean_episode_reward": float(np.mean(rewards)),
                    "median_episode_reward": float(np.median(rewards)),
                }
            )

        for name in sorted(self.step_sums.keys()):
            count = max(self.step_counts[name], 1)
            results[name] = float(self.step_sums[name] / count)

        for name in sorted(self.episode_sums.keys()):
            values = np.asarray(self.episode_sums[name], dtype=np.float64)
            if values.size:
                results[f"episode_rew_{name}"] = float(np.mean(values) / max(env.max_episode_length_s, 1e-6))

        return results


def write_outputs(results, args, load_path):
    out_dir = args.out_dir
    if not os.path.isabs(out_dir):
        out_dir = os.path.join(LEGGED_GYM_ROOT_DIR, out_dir)
    os.makedirs(out_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = args.out_prefix or f"{args.task}_{timestamp}"
    json_path = os.path.join(out_dir, f"{prefix}.json")
    csv_path = os.path.join(out_dir, f"{prefix}.csv")

    payload = {
        "metadata": {
            "task": args.task,
            "load_path": load_path,
            "num_envs": args.num_envs,
            "episodes": args.episodes,
            "flat_terrain": args.flat_terrain,
            "keep_domain_rand": args.keep_domain_rand,
            "enable_pushes": args.enable_pushes,
            "sim_device": args.sim_device,
            "rl_device": args.rl_device,
            "seed": args.seed,
        },
        "metrics": results,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for key in sorted(results.keys()):
            writer.writerow([key, results[key]])

    return json_path, csv_path


def main():
    args = get_eval_args()
    env, _, train_cfg = make_eval_env(args)
    policy, load_path = load_policy(env, train_cfg, args)
    obs = env.get_observations()

    if args.max_steps > 0:
        max_steps = args.max_steps
    else:
        max_steps = int(env.max_episode_length * np.ceil(args.episodes / env.num_envs) * 1.25)
        max_steps = max(max_steps, int(env.max_episode_length))

    accumulator = MetricAccumulator(env.num_envs, env.device)
    completed = 0

    with torch.inference_mode():
        for step in range(1, max_steps + 1):
            policy_info = {}
            actions = policy(obs, policy_info)
            obs, rewards, dones, infos = env.step(actions.detach())

            accumulator.update_step_metrics(env, rewards, policy_info)
            done_ids = dones.nonzero(as_tuple=False).flatten()
            accumulator.update_done_metrics(env, done_ids)
            completed = len(accumulator.completed_lengths)

            if step % 100 == 0 or completed >= args.episodes:
                print(f"eval step {step}/{max_steps}, completed episodes {completed}/{args.episodes}")
            if completed >= args.episodes:
                break

    results = accumulator.summary(env, step, args.episodes)
    json_path, csv_path = write_outputs(results, args, load_path)

    print("\nEvaluation summary")
    for key in [
        "completed_episodes",
        "survival_rate",
        "fall_rate",
        "mean_episode_length_seconds",
        "mean_episode_reward",
        "lin_vel_x_mae",
        "lin_vel_y_mae",
        "yaw_rate_mae",
        "ee_pos_error_mean",
        "ee_pos_success_5cm",
        "ee_force_mae",
        "torque_usage_mean",
        "torque_saturation_rate",
    ]:
        if key in results:
            print(f"{key}: {results[key]:.6g}" if isinstance(results[key], float) else f"{key}: {results[key]}")
    print(f"\nWrote JSON: {json_path}")
    print(f"Wrote CSV:  {csv_path}")


if __name__ == "__main__":
    main()
