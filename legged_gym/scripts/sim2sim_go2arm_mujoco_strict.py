"""Strict MuJoCo sim2sim runner for the go2arm_pos_force policy.

This script is intentionally explicit about every training-to-MuJoCo contract:

* controlled joint order
* observation layout
* quaternion convention
* base velocity frame
* PD target and torque limits
* policy/control timestep vs MuJoCo internal timestep

It avoids importing legged_gym.envs.__init__ so it can run without Isaac Gym.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import re
import sys
import tempfile
import time
import types
import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from legged_gym.b2_gym_learn.ppo_cse_pf.actor_critic import ActorCritic


CONTROLLED_JOINTS = [
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_calf_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_calf_joint",
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6",
]
NUM_CONTROLLED = len(CONTROLLED_JOINTS)

DEFAULT_MJCF_MODEL = ROOT / "resources/robots/go2arm/mujoco/go2_with_arm_unilab_base_quat_training.xml"
DEFAULT_URDF_MODEL = ROOT / "resources/robots/go2arm/go2arm.urdf"
LOG_ROOT = ROOT / "logs/go2arm_pos_force"
GLFW_KEY_LEFT = 263
GLFW_KEY_RIGHT = 262
GLFW_KEY_DOWN = 264
GLFW_KEY_UP = 265


@dataclass(frozen=True)
class ObsSlices:
    body_orientation: slice
    base_ang_vel: slice
    dof_pos: slice
    dof_vel: slice
    last_actions: slice
    gait: slice
    commands: slice


OBS_SLICES = ObsSlices(
    body_orientation=slice(0, 2),
    base_ang_vel=slice(2, 5),
    dof_pos=slice(5, 23),
    dof_vel=slice(23, 41),
    last_actions=slice(41, 59),
    gait=slice(59, 61),
    commands=slice(61, 76),
)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_cfg_classes():
    envs_pkg = types.ModuleType("legged_gym.envs")
    envs_pkg.__path__ = [str(ROOT / "legged_gym/envs")]
    base_pkg = types.ModuleType("legged_gym.envs.base")
    base_pkg.__path__ = [str(ROOT / "legged_gym/envs/base")]
    go2arm_pkg = types.ModuleType("legged_gym.envs.go2arm")
    go2arm_pkg.__path__ = [str(ROOT / "legged_gym/envs/go2arm")]
    sys.modules.setdefault("legged_gym.envs", envs_pkg)
    sys.modules.setdefault("legged_gym.envs.base", base_pkg)
    sys.modules.setdefault("legged_gym.envs.go2arm", go2arm_pkg)

    load_module("legged_gym.envs.base.base_config", ROOT / "legged_gym/envs/base/base_config.py")
    load_module(
        "legged_gym.envs.base.legged_robot_config",
        ROOT / "legged_gym/envs/base/legged_robot_config.py",
    )
    cfg_module = load_module(
        "legged_gym.envs.go2arm.go2arm_pos_force_config",
        ROOT / "legged_gym/envs/go2arm/go2arm_pos_force_config.py",
    )
    return cfg_module.Go2ArmPosForceRoughCfg, cfg_module.Go2ArmPosForceRoughCfgPPO


Go2ArmPosForceRoughCfg, Go2ArmPosForceRoughCfgPPO = load_cfg_classes()


def parse_args():
    cfg = Go2ArmPosForceRoughCfg()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MJCF_MODEL)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--load-run", type=str, default=None)
    parser.add_argument("--checkpoint-iter", type=int, default=-1)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--print-every", type=int, default=100)
    parser.add_argument("--fail-on-fall", action="store_true")
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--realtime", action="store_true")

    parser.add_argument("--lin-vel-x", type=float, default=0.25)
    parser.add_argument("--lin-vel-y", type=float, default=0.0)
    parser.add_argument("--ang-vel-yaw", type=float, default=0.0)
    parser.add_argument(
        "--base-command-keys",
        action="store_true",
        help="With --viewer, use W/S/A/D/Q/E to increment base velocity commands. X stops, C restores CLI defaults.",
    )
    parser.add_argument("--key-lin-vel", type=float, default=0.1, help="Linear velocity increment per key press.")
    parser.add_argument("--key-yaw-vel", type=float, default=0.1, help="Yaw velocity increment per key press.")
    parser.add_argument(
        "--base-command-slew-lin",
        type=float,
        default=0.6,
        help="Max linear command change per second from keyboard targets. <=0 disables slew limiting.",
    )
    parser.add_argument(
        "--base-command-slew-yaw",
        type=float,
        default=1.0,
        help="Max yaw command change per second from keyboard targets. <=0 disables slew limiting.",
    )
    parser.add_argument("--ee-radius", type=float, default=cfg.goal_ee.ranges.init_pos_start[0])
    parser.add_argument("--ee-pitch", type=float, default=cfg.goal_ee.ranges.init_pos_start[1])
    parser.add_argument("--ee-yaw", type=float, default=cfg.goal_ee.ranges.init_pos_start[2])
    parser.add_argument("--ee-target-radius", type=float, default=cfg.goal_ee.ranges.init_pos_end[0])
    parser.add_argument("--ee-target-pitch", type=float, default=cfg.goal_ee.ranges.init_pos_end[1])
    parser.add_argument("--ee-target-yaw", type=float, default=cfg.goal_ee.ranges.init_pos_end[2])
    parser.add_argument("--ee-traj-time", type=float, default=2.0)
    parser.add_argument(
        "--hold-ee-start",
        action="store_true",
        help="Hold the initial EE spherical command instead of running the startup start->target trajectory.",
    )
    parser.add_argument(
        "--initial-ee-traj",
        action="store_true",
        help="Run the startup EE start->target trajectory instead of holding the initial EE command.",
    )
    parser.add_argument("--ee-roll-cmd", type=float, default=0.0)
    parser.add_argument("--ee-pitch-cmd", type=float, default=0.0)
    parser.add_argument("--ee-yaw-cmd", type=float, default=0.0)
    parser.add_argument("--ee-force-x", type=float, default=0.0)
    parser.add_argument("--ee-force-y", type=float, default=0.0)
    parser.add_argument("--ee-force-z", type=float, default=0.0)
    parser.add_argument("--base-force-x", type=float, default=0.0)
    parser.add_argument("--base-force-y", type=float, default=0.0)
    parser.add_argument("--base-force-z", type=float, default=0.0)
    parser.add_argument(
        "--apply-command-forces",
        action="store_true",
        help="Physically apply commands[9:15] as external MuJoCo forces. Off by default.",
    )
    parser.add_argument(
        "--force-start-time",
        type=float,
        default=0.0,
        help="Seconds before commands[9:15] become active. Applies to both policy obs and physical force application.",
    )
    parser.add_argument(
        "--force-duration",
        type=float,
        default=-1.0,
        help="Seconds to keep commands[9:15] active after --force-start-time. <0 keeps them active forever.",
    )
    parser.add_argument(
        "--force-ramp-time",
        type=float,
        default=0.0,
        help="Seconds used to ramp force commands in/out. 0 applies a step change.",
    )
    parser.add_argument(
        "--force-command-keys",
        action="store_true",
        help="With --viewer, trigger fixed-duration force pulses from the keyboard.",
    )
    parser.add_argument(
        "--key-base-force",
        type=float,
        default=abs(cfg.commands.max_push_force_xyz_base_cmd[1]),
        help="Base force magnitude for keyboard force pulses.",
    )
    parser.add_argument(
        "--key-ee-force",
        type=float,
        default=abs(cfg.commands.max_push_force_xyz_gripper_cmd[1]),
        help="EE force magnitude for keyboard force pulses.",
    )
    parser.add_argument(
        "--key-force-duration",
        type=float,
        default=1.0,
        help="Duration in seconds for each keyboard force pulse.",
    )

    parser.add_argument("--base-height", type=float, default=cfg.init_state.pos[2])
    parser.add_argument("--reset-height", choices=["auto", "cfg"], default="auto")
    parser.add_argument("--floor-friction", type=float, default=None)
    parser.add_argument("--floor-size", type=float, default=50.0)
    parser.add_argument("--no-floor", action="store_true")
    parser.add_argument(
        "--contact-margin",
        type=float,
        default=cfg.sim.physx.contact_offset,
        help="Robot/floor contact margin. Defaults to Isaac Gym contact_offset.",
    )
    parser.add_argument(
        "--physics-dt",
        type=float,
        default=None,
        help="MuJoCo internal dt. Defaults to cfg.sim.dt / 2; policy dt is unchanged.",
    )
    parser.add_argument("--integrator", choices=["euler", "implicitfast", "implicit", "rk4"], default="euler")
    parser.add_argument(
        "--self-collision-mode",
        choices=["selective", "disabled"],
        default="selective",
        help="selective keeps source-model contact excludes; disabled removes robot self-collisions.",
    )
    parser.add_argument(
        "--enable-self-collisions",
        action="store_true",
        help="Deprecated alias for --self-collision-mode selective.",
    )

    parser.add_argument("--zero-actions", action="store_true")
    parser.add_argument("--action-clip", type=float, default=None)
    parser.add_argument("--action-filter", type=float, default=1.0)
    parser.add_argument(
        "--control-mode",
        choices=["mjcf-position", "training-pd"],
        default="mjcf-position",
        help=(
            "mjcf-position sends policy position targets to MJCF actuators via data.ctrl. "
            "training-pd reproduces IsaacGym training PD and writes torques to qfrc_applied."
        ),
    )
    parser.add_argument(
        "--actuator-profile",
        choices=["xml", "training"],
        default="xml",
        help=(
            "Only affects mjcf-position mode. 'xml' uses the MJCF actuator gains/limits. "
            "'training' rewrites MJCF actuator gains/limits to the IsaacGym training PD while still using data.ctrl."
        ),
    )
    parser.add_argument("--kp-scale", type=float, default=1.0)
    parser.add_argument("--kd-scale", type=float, default=1.0)
    parser.add_argument(
        "--keep-mjcf-actuators",
        action="store_true",
        help="Only affects training-pd mode. Keeps MJCF actuators active in addition to qfrc_applied.",
    )
    parser.add_argument("--zero-passive-dynamics", action="store_true")
    parser.add_argument("--warmup-zero-steps", type=int, default=1)
    parser.add_argument("--history-init", choices=["zeros", "repeat"], default="zeros")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--debug-torques", action="store_true")
    parser.add_argument("--debug-contacts", action="store_true")
    parser.add_argument("--verbose-policy", action="store_true")
    parser.add_argument(
        "--ee-command-keys",
        action="store_true",
        help="With --viewer, use I/K radius, U/O pitch, J/L yaw to increment the EE spherical target.",
    )
    parser.add_argument("--key-ee-radius", type=float, default=0.02, help="EE radius increment per key press.")
    parser.add_argument("--key-ee-angle", type=float, default=0.05, help="EE pitch/yaw increment per key press.")
    parser.add_argument(
        "--ee-command-slew-radius",
        type=float,
        default=0.25,
        help="Max EE radius command change per second. <=0 disables slew limiting.",
    )
    parser.add_argument(
        "--ee-command-slew-angle",
        type=float,
        default=0.8,
        help="Max EE pitch/yaw command change per second. <=0 disables slew limiting.",
    )
    parser.add_argument(
        "--allow-joint-order-mismatch",
        action="store_true",
        help="Do not fail if MuJoCo joint order differs. For diagnostics only.",
    )
    return parser.parse_args()


def latest_checkpoint(load_run: str | None, checkpoint_iter: int) -> Path:
    if load_run:
        run_dir = LOG_ROOT / load_run
    else:
        run_dirs = [path for path in LOG_ROOT.iterdir() if path.is_dir() and path.name != "exported"]
        if not run_dirs:
            raise FileNotFoundError(f"No run directories under {LOG_ROOT}")
        run_dir = max(run_dirs, key=lambda path: path.stat().st_mtime)

    if checkpoint_iter >= 0:
        checkpoint = run_dir / f"model_{checkpoint_iter}.pt"
        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)
        return checkpoint

    model_re = re.compile(r"model_(\d+)\.pt$")
    candidates = []
    for path in run_dir.glob("model_*.pt"):
        match = model_re.match(path.name)
        if match:
            candidates.append((int(match.group(1)), path))
    if not candidates:
        raise FileNotFoundError(f"No model_*.pt files in {run_dir}")
    return max(candidates, key=lambda item: item[0])[1]


def command_scale(cfg) -> np.ndarray:
    scales = cfg.normalization.obs_scales
    return np.array(
        [
            scales.lin_vel,
            scales.lin_vel,
            scales.ang_vel,
            scales.ee_sphe_radius_cmd,
            scales.ee_sphe_pitch_cmd,
            scales.ee_sphe_yaw_cmd,
            scales.end_effector_roll_cmd,
            scales.end_effector_pitch_cmd,
            scales.end_effector_yaw_cmd,
            scales.ee_force,
            scales.ee_force,
            scales.ee_force,
            scales.base_force,
            scales.base_force,
            scales.base_force,
        ],
        dtype=np.float32,
    )


def make_commands(args, cfg) -> np.ndarray:
    commands = np.zeros(cfg.commands.num_commands, dtype=np.float32)
    commands[0] = args.lin_vel_x
    commands[1] = args.lin_vel_y
    commands[2] = args.ang_vel_yaw
    commands[3] = args.ee_radius
    commands[4] = args.ee_pitch
    commands[5] = args.ee_yaw
    commands[6] = args.ee_roll_cmd
    commands[7] = args.ee_pitch_cmd
    commands[8] = args.ee_yaw_cmd
    commands[9] = args.ee_force_x
    commands[10] = args.ee_force_y
    commands[11] = args.ee_force_z
    commands[12] = args.base_force_x
    commands[13] = args.base_force_y
    commands[14] = args.base_force_z
    return commands


def base_command_limits(cfg) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.array(
            [
                cfg.commands.ranges.lin_vel_x[0],
                cfg.commands.ranges.lin_vel_y[0],
                cfg.commands.ranges.ang_vel_yaw[0],
            ],
            dtype=np.float32,
        ),
        np.array(
            [
                cfg.commands.ranges.lin_vel_x[1],
                cfg.commands.ranges.lin_vel_y[1],
                cfg.commands.ranges.ang_vel_yaw[1],
            ],
            dtype=np.float32,
        ),
    )


def clamp_base_command(command: np.ndarray, cfg) -> np.ndarray:
    lower, upper = base_command_limits(cfg)
    return np.clip(command.astype(np.float32), lower, upper)


def slew_base_command(current: np.ndarray, target: np.ndarray, args, control_dt: float) -> np.ndarray:
    rates = np.array(
        [args.base_command_slew_lin, args.base_command_slew_lin, args.base_command_slew_yaw],
        dtype=np.float32,
    )
    max_delta = np.where(rates > 0.0, rates * float(control_dt), np.inf).astype(np.float32)
    delta = np.clip(target.astype(np.float32) - current.astype(np.float32), -max_delta, max_delta)
    return current.astype(np.float32) + delta


def clamp_ee_command(command: np.ndarray, cfg) -> np.ndarray:
    lower = np.array(
        [
            cfg.goal_ee.ranges.pos_l[0],
            cfg.goal_ee.ranges.pos_p[0],
            cfg.goal_ee.ranges.pos_y[0],
        ],
        dtype=np.float32,
    )
    upper = np.array(
        [
            cfg.goal_ee.ranges.pos_l[1],
            cfg.goal_ee.ranges.pos_p[1],
            cfg.goal_ee.ranges.pos_y[1],
        ],
        dtype=np.float32,
    )
    return np.clip(command.astype(np.float32), lower, upper)


def slew_ee_command(current: np.ndarray, target: np.ndarray, args, control_dt: float) -> np.ndarray:
    rates = np.array(
        [args.ee_command_slew_radius, args.ee_command_slew_angle, args.ee_command_slew_angle],
        dtype=np.float32,
    )
    max_delta = np.where(rates > 0.0, rates * float(control_dt), np.inf).astype(np.float32)
    delta = np.clip(target.astype(np.float32) - current.astype(np.float32), -max_delta, max_delta)
    return current.astype(np.float32) + delta


def base_command_event_from_key(key: int, args) -> tuple[str, str, np.ndarray] | None:
    delta_map = {
        ord("w"): ("vx+", [args.key_lin_vel, 0.0, 0.0]),
        ord("W"): ("vx+", [args.key_lin_vel, 0.0, 0.0]),
        ord("s"): ("vx-", [-args.key_lin_vel, 0.0, 0.0]),
        ord("S"): ("vx-", [-args.key_lin_vel, 0.0, 0.0]),
        ord("a"): ("vy+", [0.0, args.key_lin_vel, 0.0]),
        ord("A"): ("vy+", [0.0, args.key_lin_vel, 0.0]),
        ord("d"): ("vy-", [0.0, -args.key_lin_vel, 0.0]),
        ord("D"): ("vy-", [0.0, -args.key_lin_vel, 0.0]),
        ord("q"): ("yaw+", [0.0, 0.0, args.key_yaw_vel]),
        ord("Q"): ("yaw+", [0.0, 0.0, args.key_yaw_vel]),
        ord("e"): ("yaw-", [0.0, 0.0, -args.key_yaw_vel]),
        ord("E"): ("yaw-", [0.0, 0.0, -args.key_yaw_vel]),
    }
    set_map = {
        ord("x"): ("stop", [0.0, 0.0, 0.0]),
        ord("X"): ("stop", [0.0, 0.0, 0.0]),
        ord("c"): ("cli_default", [args.lin_vel_x, args.lin_vel_y, args.ang_vel_yaw]),
        ord("C"): ("cli_default", [args.lin_vel_x, args.lin_vel_y, args.ang_vel_yaw]),
    }
    if key in delta_map:
        name, command = delta_map[key]
        return name, "delta", np.array(command, dtype=np.float32)
    if key in set_map:
        name, command = set_map[key]
        return name, "set", np.array(command, dtype=np.float32)
    return None


def ee_command_event_from_key(key: int, args) -> tuple[str, str, np.ndarray] | None:
    delta_map = {
        ord("i"): ("radius+", [args.key_ee_radius, 0.0, 0.0]),
        ord("I"): ("radius+", [args.key_ee_radius, 0.0, 0.0]),
        ord("k"): ("radius-", [-args.key_ee_radius, 0.0, 0.0]),
        ord("K"): ("radius-", [-args.key_ee_radius, 0.0, 0.0]),
        ord("u"): ("pitch+", [0.0, args.key_ee_angle, 0.0]),
        ord("U"): ("pitch+", [0.0, args.key_ee_angle, 0.0]),
        ord("o"): ("pitch-", [0.0, -args.key_ee_angle, 0.0]),
        ord("O"): ("pitch-", [0.0, -args.key_ee_angle, 0.0]),
        ord("j"): ("yaw+", [0.0, 0.0, args.key_ee_angle]),
        ord("J"): ("yaw+", [0.0, 0.0, args.key_ee_angle]),
        ord("l"): ("yaw-", [0.0, 0.0, -args.key_ee_angle]),
        ord("L"): ("yaw-", [0.0, 0.0, -args.key_ee_angle]),
    }
    set_map = {
        ord("m"): ("cli_start", [args.ee_radius, args.ee_pitch, args.ee_yaw]),
        ord("M"): ("cli_start", [args.ee_radius, args.ee_pitch, args.ee_yaw]),
    }
    if key in delta_map:
        name, command = delta_map[key]
        return name, "delta", np.array(command, dtype=np.float32)
    if key in set_map:
        name, command = set_map[key]
        return name, "set", np.array(command, dtype=np.float32)
    return None


def force_command_event_from_key(key: int, args) -> tuple[str, np.ndarray] | None:
    magnitude_base = float(args.key_base_force)
    magnitude_ee = float(args.key_ee_force)
    force_map = {
        GLFW_KEY_UP: ("base_x+", [0.0, 0.0, 0.0, magnitude_base, 0.0, 0.0]),
        GLFW_KEY_DOWN: ("base_x-", [0.0, 0.0, 0.0, -magnitude_base, 0.0, 0.0]),
        GLFW_KEY_LEFT: ("base_y+", [0.0, 0.0, 0.0, 0.0, magnitude_base, 0.0]),
        GLFW_KEY_RIGHT: ("base_y-", [0.0, 0.0, 0.0, 0.0, -magnitude_base, 0.0]),
        ord("f"): ("ee_x+", [magnitude_ee, 0.0, 0.0, 0.0, 0.0, 0.0]),
        ord("F"): ("ee_x+", [magnitude_ee, 0.0, 0.0, 0.0, 0.0, 0.0]),
        ord("v"): ("ee_z-", [0.0, 0.0, -magnitude_ee, 0.0, 0.0, 0.0]),
        ord("V"): ("ee_z-", [0.0, 0.0, -magnitude_ee, 0.0, 0.0, 0.0]),
    }
    if key not in force_map:
        return None
    name, force = force_map[key]
    return name, np.array(force, dtype=np.float32)


class ForcePulseController:
    def __init__(self, duration_s: float):
        self.duration_s = max(0.0, float(duration_s))
        self.ee_force = np.zeros(3, dtype=np.float32)
        self.base_force = np.zeros(3, dtype=np.float32)
        self.ee_end_s = 0.0
        self.base_end_s = 0.0

    def trigger(self, force: np.ndarray, elapsed_s: float):
        force = force.astype(np.float32)
        end_s = float(elapsed_s) + self.duration_s
        if np.any(force[:3]):
            self.ee_force[:] = force[:3]
            self.ee_end_s = end_s
        if np.any(force[3:]):
            self.base_force[:] = force[3:]
            self.base_end_s = end_s

    def current(self, elapsed_s: float) -> np.ndarray:
        force = np.zeros(6, dtype=np.float32)
        if float(elapsed_s) < self.ee_end_s:
            force[:3] = self.ee_force
        if float(elapsed_s) < self.base_end_s:
            force[3:] = self.base_force
        return force


def print_keyboard_help(args):
    if args.base_command_keys:
        print(
            "base_command_keys: "
            f"W/S vx +=/-={args.key_lin_vel:.3f}, "
            f"A/D vy +=/-={args.key_lin_vel:.3f}, "
            f"Q/E yaw +=/-={args.key_yaw_vel:.3f}, "
            f"X target zero, C target CLI default, "
            f"slew lin={args.base_command_slew_lin:.3f}/s yaw={args.base_command_slew_yaw:.3f}/s"
        )
    if args.ee_command_keys:
        print(
            "ee_command_keys: "
            f"I/K radius +=/-={args.key_ee_radius:.3f}, "
            f"U/O pitch +=/-={args.key_ee_angle:.3f}, "
            f"J/L yaw +=/-={args.key_ee_angle:.3f}, "
            "M target CLI start, "
            f"slew radius={args.ee_command_slew_radius:.3f}/s angle={args.ee_command_slew_angle:.3f}/s"
        )
    if args.force_command_keys:
        print(
            "force_command_keys: "
            f"ArrowUp/Down base Fx +=/-{args.key_base_force:.1f}N, "
            f"ArrowLeft/Right base Fy +=/-{args.key_base_force:.1f}N, "
            f"F EE Fx +{args.key_ee_force:.1f}N, "
            f"V EE Fz -{args.key_ee_force:.1f}N, "
            f"duration={args.key_force_duration:.2f}s"
        )
    if args.base_command_keys or args.ee_command_keys or args.force_command_keys:
        print("  h: print this help")


def update_ee_command(commands: np.ndarray, args, elapsed_s: float):
    start = np.array([args.ee_radius, args.ee_pitch, args.ee_yaw], dtype=np.float32)
    if args.hold_ee_start:
        commands[3:6] = start
        return
    target = np.array([args.ee_target_radius, args.ee_target_pitch, args.ee_target_yaw], dtype=np.float32)
    if args.ee_traj_time <= 0.0:
        commands[3:6] = target
    else:
        blend = float(np.clip(elapsed_s / args.ee_traj_time, 0.0, 1.0))
        commands[3:6] = (1.0 - blend) * start + blend * target


def force_schedule_scale(elapsed_s: float, args) -> float:
    start_time = max(0.0, float(args.force_start_time))
    ramp_time = max(0.0, float(args.force_ramp_time))
    duration = float(args.force_duration)
    if elapsed_s < start_time:
        return 0.0
    if duration >= 0.0 and elapsed_s > start_time + duration:
        return 0.0

    scale = 1.0
    if ramp_time > 0.0:
        scale = min(scale, (elapsed_s - start_time) / ramp_time)
        if duration >= 0.0:
            scale = min(scale, (start_time + duration - elapsed_s) / ramp_time)
    return float(np.clip(scale, 0.0, 1.0))


def model_is_urdf(path: Path) -> bool:
    return path.suffix.lower() == ".urdf"


def sanitize_urdf_for_mujoco(src: Path, dst: Path) -> list[str]:
    tree = ET.parse(src)
    root = tree.getroot()
    patched = []
    for link in root.findall("link"):
        inertial = link.find("inertial")
        if inertial is None:
            continue
        mass_el = inertial.find("mass")
        inertia_el = inertial.find("inertia")
        if mass_el is None or inertia_el is None:
            continue

        mass = float(mass_el.attrib.get("value", "0"))
        inertia = np.array(
            [
                [
                    float(inertia_el.attrib.get("ixx", "0")),
                    float(inertia_el.attrib.get("ixy", "0")),
                    float(inertia_el.attrib.get("ixz", "0")),
                ],
                [
                    float(inertia_el.attrib.get("ixy", "0")),
                    float(inertia_el.attrib.get("iyy", "0")),
                    float(inertia_el.attrib.get("iyz", "0")),
                ],
                [
                    float(inertia_el.attrib.get("ixz", "0")),
                    float(inertia_el.attrib.get("iyz", "0")),
                    float(inertia_el.attrib.get("izz", "0")),
                ],
            ],
            dtype=np.float64,
        )
        eig_min = float(np.linalg.eigvalsh(inertia).min())
        if mass < 1e-6 or eig_min <= 1e-12:
            mass_el.set("value", "0.001")
            inertia_el.set("ixx", "1e-6")
            inertia_el.set("ixy", "0")
            inertia_el.set("ixz", "0")
            inertia_el.set("iyy", "1e-6")
            inertia_el.set("iyz", "0")
            inertia_el.set("izz", "1e-6")
            patched.append(link.attrib.get("name", "<unnamed>"))

    tree.write(dst, encoding="utf-8", xml_declaration=True)
    return patched


def iter_body_geoms(body):
    geom = body.first_geom()
    while geom is not None:
        yield geom
        geom = body.next_geom(geom)

    child = body.first_body()
    while child is not None:
        yield from iter_body_geoms(child)
        child = body.next_body(child)


def worldbody_geom(spec, name: str):
    geom = spec.worldbody.first_geom()
    while geom is not None:
        if geom.name == name:
            return geom
        geom = geom.next_geom()
    return None


def add_floor(spec, cfg, floor_size: float, floor_friction: float | None):
    floor = worldbody_geom(spec, "floor")
    if floor is None:
        floor = spec.worldbody.add_geom()
        floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [float(floor_size), float(floor_size), 0.05]
    floor.rgba = [0.35, 0.38, 0.42, 1.0]
    floor.friction = [
        float(cfg.terrain.static_friction if floor_friction is None else floor_friction),
        0.005,
        0.0001,
    ]
    floor.contype = 2
    floor.conaffinity = 1


def disable_self_collisions(spec):
    for geom in iter_body_geoms(spec.worldbody):
        name = geom.name or ""
        if name == "floor":
            continue
        if geom.contype == 0 and geom.conaffinity == 0:
            continue
        geom.contype = 1
        geom.conaffinity = 2


def apply_contact_params(model, cfg, floor_friction: float | None, contact_margin: float):
    friction = float(cfg.terrain.static_friction if floor_friction is None else floor_friction)
    for geom_id in range(model.ngeom):
        model.geom_friction[geom_id] = [friction, 0.005, 0.0001]
        model.geom_margin[geom_id] = float(contact_margin)
        model.geom_gap[geom_id] = 0.0
        model.geom_condim[geom_id] = 3
        model.geom_solref[geom_id] = [0.02, 1.0]
        model.geom_solimp[geom_id] = [0.9, 0.95, 0.001, 0.5, 2.0]


def build_model(model_path: Path, cfg, args) -> tuple[mujoco.MjModel, list[str]]:
    patched_links: list[str] = []
    with tempfile.TemporaryDirectory(prefix="go2arm_strict_") as tmpdir:
        load_path = model_path
        if model_is_urdf(model_path):
            load_path = Path(tmpdir) / "go2arm_sanitized.urdf"
            patched_links = sanitize_urdf_for_mujoco(model_path, load_path)

        spec = mujoco.MjSpec()
        spec.from_file(str(load_path))

        if model_is_urdf(model_path):
            root_body = spec.worldbody.first_body()
            if root_body is None:
                raise RuntimeError("URDF import produced no robot body.")
            freejoint = root_body.add_freejoint()
            freejoint.name = "floating_base"

        if not args.no_floor:
            add_floor(spec, cfg, args.floor_size, args.floor_friction)
        if args.enable_self_collisions:
            args.self_collision_mode = "selective"
        if args.self_collision_mode == "disabled":
            disable_self_collisions(spec)

        model = spec.compile()

    model.opt.timestep = float(cfg.sim.dt * 0.5 if args.physics_dt is None else args.physics_dt)
    model.opt.gravity[:] = np.asarray(cfg.sim.gravity, dtype=np.float64)
    integrators = {
        "euler": mujoco.mjtIntegrator.mjINT_EULER,
        "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
        "implicit": mujoco.mjtIntegrator.mjINT_IMPLICIT,
        "rk4": mujoco.mjtIntegrator.mjINT_RK4,
    }
    model.opt.integrator = integrators[args.integrator]
    apply_contact_params(model, cfg, args.floor_friction, args.contact_margin)
    return model, patched_links


def movable_joint_names(model) -> list[str]:
    names = []
    for joint_id in range(model.njnt):
        if model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_FREE:
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        if name:
            names.append(name)
    return names


def joint_id(model, name: str) -> int:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if jid < 0:
        raise KeyError(f"Missing MuJoCo joint {name}")
    return int(jid)


def body_id(model, candidates: list[str]) -> tuple[int, str]:
    for name in candidates:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid >= 0:
            return int(bid), name
    available = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, idx) for idx in range(model.nbody)]
    raise KeyError(f"No body found from {candidates}. Available bodies: {available}")


def freejoint_qpos_addr(model) -> int:
    for joint_id_ in range(model.njnt):
        if model.jnt_type[joint_id_] == mujoco.mjtJoint.mjJNT_FREE:
            return int(model.jnt_qposadr[joint_id_])
    raise RuntimeError("Model has no freejoint qpos.")


def freejoint_dof_addr(model) -> int:
    for joint_id_ in range(model.njnt):
        if model.jnt_type[joint_id_] == mujoco.mjtJoint.mjJNT_FREE:
            return int(model.jnt_dofadr[joint_id_])
    raise RuntimeError("Model has no freejoint qvel.")


def parse_file_effort_limits(path: Path) -> dict[str, float]:
    root = ET.parse(path).getroot()
    efforts: dict[str, float] = {}
    if root.tag == "robot":
        for joint in root.findall("joint"):
            name = joint.attrib.get("name")
            limit = joint.find("limit")
            if name and limit is not None and "effort" in limit.attrib:
                efforts[name] = float(limit.attrib["effort"])
    elif root.tag == "mujoco":
        for actuator in root.findall("./actuator/*"):
            joint_name = actuator.attrib.get("joint")
            force_range = actuator.attrib.get("forcerange") or actuator.attrib.get("ctrlrange")
            if joint_name and force_range:
                lo, hi = [float(value) for value in force_range.split()]
                efforts[joint_name] = max(abs(lo), abs(hi))
    return efforts


def training_torque_limits(joint_names: list[str]) -> np.ndarray:
    efforts = parse_file_effort_limits(DEFAULT_URDF_MODEL)
    missing = [name for name in joint_names if name not in efforts]
    if missing:
        raise KeyError(f"Missing training URDF effort limits for {missing}")
    return np.array([efforts[name] for name in joint_names], dtype=np.float32)


def make_default_dof_pos(joint_names: list[str], cfg) -> np.ndarray:
    missing = [name for name in joint_names if name not in cfg.init_state.default_joint_angles]
    if missing:
        raise KeyError(f"Missing default joint angles for {missing}")
    return np.array([cfg.init_state.default_joint_angles[name] for name in joint_names], dtype=np.float32)


def make_pd_gains(joint_names: list[str], cfg, kp_scale: float, kd_scale: float) -> tuple[np.ndarray, np.ndarray]:
    p_gains = np.zeros(len(joint_names), dtype=np.float32)
    d_gains = np.zeros(len(joint_names), dtype=np.float32)
    for i, name in enumerate(joint_names):
        matched = False
        for key, kp in cfg.control.stiffness.items():
            if key in name:
                p_gains[i] = float(kp) * kp_scale
                d_gains[i] = float(cfg.control.damping[key]) * kd_scale
                matched = True
                break
        if not matched:
            raise KeyError(f"No PD gains matched joint {name}")
    return p_gains, d_gains


def disable_mjcf_actuators(model):
    model.actuator_gainprm[:] = 0.0
    model.actuator_biasprm[:] = 0.0


def actuator_ids_for_joints(model, joint_ids: list[int], joint_names: list[str]) -> np.ndarray:
    actuator_ids = []
    for joint_id_, joint_name in zip(joint_ids, joint_names):
        matches = []
        for actuator_id in range(model.nu):
            if model.actuator_trntype[actuator_id] != mujoco.mjtTrn.mjTRN_JOINT:
                continue
            if int(model.actuator_trnid[actuator_id, 0]) == int(joint_id_):
                matches.append(actuator_id)
        if len(matches) != 1:
            raise RuntimeError(f"Expected one actuator for joint {joint_name}, found {matches}")
        actuator_ids.append(matches[0])
    return np.array(actuator_ids, dtype=np.int32)


def actuator_force_limits(model, actuator_ids: np.ndarray) -> np.ndarray:
    limits = []
    for actuator_id in actuator_ids:
        lo, hi = model.actuator_forcerange[int(actuator_id)]
        if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
            limits.append(np.inf)
        else:
            limits.append(max(abs(float(lo)), abs(float(hi))))
    return np.array(limits, dtype=np.float32)


def configure_training_position_actuators(
    model,
    actuator_ids: np.ndarray,
    p_gains: np.ndarray,
    d_gains: np.ndarray,
    torque_limits: np.ndarray,
):
    for actuator_id, kp, kd, limit in zip(actuator_ids, p_gains, d_gains, torque_limits):
        actuator_id = int(actuator_id)
        model.actuator_gainprm[actuator_id, :] = 0.0
        model.actuator_biasprm[actuator_id, :] = 0.0
        model.actuator_gainprm[actuator_id, 0] = float(kp)
        model.actuator_biasprm[actuator_id, 1] = -float(kp)
        model.actuator_biasprm[actuator_id, 2] = -float(kd)
        model.actuator_forcelimited[actuator_id] = 1
        model.actuator_forcerange[actuator_id] = [-float(limit), float(limit)]


def zero_passive_dynamics(model, dof_addr: np.ndarray):
    model.dof_armature[dof_addr] = 0.0
    model.dof_damping[dof_addr] = 0.0
    model.dof_frictionloss[dof_addr] = 0.0


def quat_wxyz_to_euler_xyz(q: np.ndarray) -> np.ndarray:
    w, x, y, z = [float(value) for value in q]
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch_arg = 2.0 * (w * y - z * x)
    pitch = np.arcsin(np.clip(pitch_arg, -1.0, 1.0))
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.array([roll, pitch, yaw], dtype=np.float32)


def rotate_yaw_frame_to_world(vector: np.ndarray, base_quat_wxyz: np.ndarray) -> np.ndarray:
    yaw = float(quat_wxyz_to_euler_xyz(base_quat_wxyz)[2])
    c = np.cos(yaw)
    s = np.sin(yaw)
    return np.array([c * vector[0] - s * vector[1], s * vector[0] + c * vector[1], vector[2]], dtype=np.float64)


def base_velocities_in_base_frame(model, data, base_body_id: int) -> tuple[np.ndarray, np.ndarray]:
    free_dof = freejoint_dof_addr(model)
    world_lin_vel = data.qvel[free_dof : free_dof + 3]
    world_from_base = data.xmat[base_body_id].reshape(3, 3)
    base_from_world = world_from_base.T
    # MuJoCo freejoint qvel stores translational velocity in world frame, but
    # rotational velocity is already expressed in the body/freejoint frame.
    # Rotating qvel[3:6] again makes the actor observation depend on absolute
    # heading and causes failures after large yaw turns.
    base_ang_vel = data.qvel[free_dof + 3 : free_dof + 6]
    return (
        (base_from_world @ world_lin_vel).astype(np.float32),
        base_ang_vel.astype(np.float32),
    )


def build_single_obs(
    model,
    data,
    cfg,
    qpos_addr: np.ndarray,
    dof_addr: np.ndarray,
    base_body_id: int,
    default_dof_pos: np.ndarray,
    last_actions: np.ndarray,
    gait_phase: float,
    commands: np.ndarray,
    commands_scale: np.ndarray,
) -> np.ndarray:
    scales = cfg.normalization.obs_scales
    base_quat = data.xquat[base_body_id].copy()
    base_rpy = quat_wxyz_to_euler_xyz(base_quat)
    _, base_ang_vel = base_velocities_in_base_frame(model, data, base_body_id)
    dof_pos = data.qpos[qpos_addr].astype(np.float32)
    dof_vel = data.qvel[dof_addr].astype(np.float32)

    obs = np.zeros(cfg.env.num_single_obs, dtype=np.float32)
    obs[OBS_SLICES.body_orientation] = base_rpy[:2]
    obs[OBS_SLICES.base_ang_vel] = base_ang_vel * scales.ang_vel
    obs[OBS_SLICES.dof_pos] = (dof_pos - default_dof_pos) * scales.dof_pos
    obs[OBS_SLICES.dof_vel] = dof_vel * scales.dof_vel
    obs[OBS_SLICES.last_actions] = last_actions
    obs[OBS_SLICES.gait] = [np.sin(2.0 * np.pi * gait_phase), np.cos(2.0 * np.pi * gait_phase)]
    obs[OBS_SLICES.commands] = commands * commands_scale

    if obs.shape[0] != cfg.env.num_single_obs:
        raise RuntimeError(f"Expected {cfg.env.num_single_obs} obs dims, got {obs.shape[0]}")
    if OBS_SLICES.commands.stop != cfg.env.num_single_obs:
        raise RuntimeError("Observation slice constants do not cover the full single observation.")
    if np.any(~np.isfinite(obs)):
        raise FloatingPointError("Non-finite observation.")
    return np.clip(obs, -cfg.normalization.clip_observations, cfg.normalization.clip_observations)


def walking_command(commands: np.ndarray, cfg) -> bool:
    return (
        abs(float(commands[0])) > cfg.commands.lin_vel_x_clip
        or abs(float(commands[1])) > cfg.commands.lin_vel_y_clip
        or abs(float(commands[2])) > cfg.commands.ang_vel_yaw_clip
    )


def apply_pd(
    data,
    qpos_addr: np.ndarray,
    dof_addr: np.ndarray,
    p_gains: np.ndarray,
    d_gains: np.ndarray,
    default_dof_pos: np.ndarray,
    torque_limits: np.ndarray,
    actions: np.ndarray,
    cfg,
) -> np.ndarray:
    dof_pos = data.qpos[qpos_addr].astype(np.float32)
    dof_vel = data.qvel[dof_addr].astype(np.float32)
    targets = default_dof_pos + actions * cfg.control.action_scale
    torques = p_gains * (targets - dof_pos) - d_gains * dof_vel
    torques = np.clip(torques, -torque_limits, torque_limits)
    data.qfrc_applied[:] = 0.0
    for torque, addr in zip(torques, dof_addr):
        data.qfrc_applied[addr] = torque
    return torques


def action_to_position_targets(default_dof_pos: np.ndarray, actions: np.ndarray, cfg) -> np.ndarray:
    return default_dof_pos + actions * cfg.control.action_scale


def apply_mjcf_position_targets(
    model,
    data,
    actuator_ids: np.ndarray,
    default_dof_pos: np.ndarray,
    actions: np.ndarray,
    cfg,
) -> np.ndarray:
    targets = action_to_position_targets(default_dof_pos, actions, cfg)
    for target, actuator_id in zip(targets, actuator_ids):
        actuator_id = int(actuator_id)
        if model.actuator_ctrllimited[actuator_id]:
            lo, hi = model.actuator_ctrlrange[actuator_id]
            target = float(np.clip(target, lo, hi))
        data.ctrl[actuator_id] = target
    data.qfrc_applied[:] = 0.0
    return data.actuator_force[actuator_ids].astype(np.float32)


def ee_force_target(model) -> tuple[int, int, str]:
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "endpoint")
    if site >= 0:
        return int(model.site_bodyid[site]), int(site), "site:endpoint"
    for name in ["ee_gripper_link", "link6"]:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid >= 0:
            return int(bid), -1, f"body:{name}"
    raise KeyError("Could not resolve EE force target.")


def apply_command_forces(model, data, commands: np.ndarray, base_body_id: int, ee_body_id: int, ee_site_id: int):
    zero_torque = np.zeros(3, dtype=np.float64)
    base_quat = data.xquat[base_body_id]
    ee_force = rotate_yaw_frame_to_world(commands[9:12].astype(np.float64), base_quat)
    base_force = rotate_yaw_frame_to_world(commands[12:15].astype(np.float64), base_quat)
    if np.any(ee_force):
        point = data.site_xpos[ee_site_id].copy() if ee_site_id >= 0 else data.xipos[ee_body_id].copy()
        mujoco.mj_applyFT(model, data, ee_force, zero_torque, point, ee_body_id, data.qfrc_applied)
    if np.any(base_force):
        point = data.xipos[base_body_id].copy()
        mujoco.mj_applyFT(model, data, base_force, zero_torque, point, base_body_id, data.qfrc_applied)


def foot_geom_ids(model) -> list[int]:
    ids = []
    for name in ["FL", "FR", "RL", "RR"]:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if gid >= 0:
            ids.append(int(gid))
    if len(ids) == 4:
        return ids
    raise KeyError("Could not find FL/FR/RL/RR foot geoms.")


def foot_bottoms(model, data) -> np.ndarray:
    bottoms = []
    for gid in foot_geom_ids(model):
        radius = float(model.geom_size[gid, 0])
        bottoms.append(float(data.geom_xpos[gid, 2] - radius))
    return np.array(bottoms, dtype=np.float64)


def model_com(model, data) -> np.ndarray:
    total_mass = float(model.body_mass.sum())
    return (data.xipos * model.body_mass.reshape(-1, 1)).sum(axis=0) / total_mass


def support_margin_xy(model, data) -> float:
    xy = np.array([data.geom_xpos[gid, :2] for gid in foot_geom_ids(model)], dtype=np.float64)
    com = model_com(model, data)
    margins = np.array([com[0] - xy[:, 0].min(), xy[:, 0].max() - com[0], com[1] - xy[:, 1].min(), xy[:, 1].max() - com[1]])
    return float(margins.min())


def reset_state(model, data, qpos_addr: np.ndarray, default_dof_pos: np.ndarray, args) -> dict[str, object]:
    free_qpos = freejoint_qpos_addr(model)
    data.qpos[:] = 0.0
    data.qvel[:] = 0.0
    data.qpos[free_qpos : free_qpos + 3] = [0.0, 0.0, float(args.base_height)]
    data.qpos[free_qpos + 3 : free_qpos + 7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[qpos_addr] = default_dof_pos
    mujoco.mj_forward(model, data)
    if args.reset_height == "auto":
        data.qpos[free_qpos + 2] += -float(foot_bottoms(model, data).min())
        mujoco.mj_forward(model, data)
    return {
        "base_z": float(data.qpos[free_qpos + 2]),
        "foot_bottoms": foot_bottoms(model, data).copy(),
        "com": model_com(model, data).copy(),
        "support_margin_xy": support_margin_xy(model, data),
    }


def contact_summary(model, data, max_pairs: int = 10) -> str:
    pairs = []
    for contact_id in range(min(data.ncon, max_pairs)):
        contact = data.contact[contact_id]
        g1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom1)) or str(int(contact.geom1))
        g2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom2)) or str(int(contact.geom2))
        pairs.append(f"{g1}:{g2}:{contact.dist:+.4f}")
    return "[" + ", ".join(pairs) + "]"


def make_policy(cfg, train_cfg, checkpoint: Path, device: torch.device, verbose: bool):
    redirect = contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())
    with redirect:
        actor_critic = ActorCritic(
            cfg.env.num_observations,
            cfg.env.num_privileged_obs,
            cfg.env.num_pred_obs,
            cfg.env.num_single_obs,
            cfg.env.num_actions,
            actor_hidden_dims=train_cfg.policy.actor_hidden_dims,
            critic_hidden_dims=train_cfg.policy.critic_hidden_dims,
            activation=getattr(train_cfg.policy, "activation", "elu"),
            init_noise_std=getattr(train_cfg.policy, "init_noise_std", 1.0),
        ).to(device)
    loaded = torch.load(checkpoint, map_location=device)
    actor_critic.load_state_dict(loaded["model_state_dict"])
    actor_critic.eval()
    return actor_critic


def print_startup(
    args,
    cfg,
    checkpoint: Path,
    model,
    patched_links,
    joint_names,
    torque_limits,
    reset_info,
    base_name: str,
    ee_target_name: str,
    force_command_target: np.ndarray,
):
    control_dt = cfg.sim.dt * cfg.control.decimation
    print(f"script: strict go2arm MuJoCo sim2sim")
    print(f"checkpoint: {checkpoint}")
    print(f"model: {args.model}")
    print(f"patched_urdf_inertials: {patched_links}")
    print(f"base_body: {base_name}")
    print(f"ee_force_target: {ee_target_name}")
    print(f"joints({len(joint_names)}): {joint_names}")
    print(f"torque_limits: {torque_limits.tolist()}")
    print(
        f"timing: cfg_sim_dt={cfg.sim.dt}, physics_dt={model.opt.timestep}, "
        f"control_dt={control_dt}, substeps={int(round(control_dt / model.opt.timestep))}"
    )
    print(
        f"model_options: control_mode={args.control_mode}, integrator={args.integrator}, "
            f"self_collisions={args.self_collision_mode}, "
        f"floor={'disabled' if args.no_floor else 'enabled'}, contact_margin={args.contact_margin}, "
        f"actuators={'mjcf-position:' + args.actuator_profile if args.control_mode == 'mjcf-position' else ('kept' if args.keep_mjcf_actuators else 'disabled')}, "
        f"passive={'zeroed' if args.zero_passive_dynamics else 'kept'}"
    )
    print(
        f"policy_options: zero_actions={args.zero_actions}, action_filter={args.action_filter}, "
        f"action_clip={args.action_clip}, kp_scale={args.kp_scale}, kd_scale={args.kd_scale}, "
        f"ee_command_keys={args.ee_command_keys}, hold_ee_start={args.hold_ee_start}, "
        f"initial_ee_traj={args.initial_ee_traj}, "
        f"base_command_keys={args.base_command_keys}, force_command_keys={args.force_command_keys}"
    )
    print(
        f"force_commands_target: ee={force_command_target[:3].tolist()}, "
        f"base={force_command_target[3:].tolist()}, "
        f"apply={args.apply_command_forces}, start={args.force_start_time:.3f}s, "
        f"duration={args.force_duration:.3f}s, ramp={args.force_ramp_time:.3f}s"
    )
    print(
        "reset: "
        f"base_z={reset_info['base_z']:.4f}, "
        f"foot_bottoms={np.round(reset_info['foot_bottoms'], 5).tolist()}, "
        f"com={np.round(reset_info['com'], 5).tolist()}, "
        f"support_margin_xy={reset_info['support_margin_xy']:+.5f}"
    )


def run(args):
    cfg = Go2ArmPosForceRoughCfg()
    train_cfg = Go2ArmPosForceRoughCfgPPO()
    if args.hold_ee_start and args.initial_ee_traj:
        raise ValueError("--hold-ee-start and --initial-ee-traj are mutually exclusive.")
    if args.ee_command_keys and not args.initial_ee_traj:
        args.hold_ee_start = True
    if args.force_command_keys:
        args.apply_command_forces = True
    if cfg.env.num_single_obs != 76 or cfg.env.num_actions != NUM_CONTROLLED:
        raise RuntimeError(
            f"Unexpected cfg dims: num_single_obs={cfg.env.num_single_obs}, num_actions={cfg.env.num_actions}"
        )

    checkpoint = args.checkpoint or latest_checkpoint(args.load_run, args.checkpoint_iter)
    checkpoint = checkpoint.resolve()

    model, patched_links = build_model(args.model.resolve(), cfg, args)
    joint_names = movable_joint_names(model)
    if joint_names[:NUM_CONTROLLED] != CONTROLLED_JOINTS:
        message = f"MuJoCo joint order mismatch. got={joint_names[:NUM_CONTROLLED]} expected={CONTROLLED_JOINTS}"
        if args.allow_joint_order_mismatch:
            print("WARNING: " + message)
        else:
            raise RuntimeError(message)

    joint_names = joint_names[:NUM_CONTROLLED]
    joint_ids = [joint_id(model, name) for name in joint_names]
    qpos_addr = np.array([model.jnt_qposadr[jid] for jid in joint_ids], dtype=np.int32)
    dof_addr = np.array([model.jnt_dofadr[jid] for jid in joint_ids], dtype=np.int32)
    actuator_ids = actuator_ids_for_joints(model, joint_ids, joint_names)

    default_dof_pos = make_default_dof_pos(joint_names, cfg)
    p_gains, d_gains = make_pd_gains(joint_names, cfg, args.kp_scale, args.kd_scale)
    training_limits = training_torque_limits(joint_names)
    if args.control_mode == "mjcf-position" and args.actuator_profile == "training":
        configure_training_position_actuators(model, actuator_ids, p_gains, d_gains, training_limits)
    torque_limits = (
        actuator_force_limits(model, actuator_ids)
        if args.control_mode == "mjcf-position"
        else training_limits
    )
    if args.control_mode == "training-pd" and not args.keep_mjcf_actuators:
        disable_mjcf_actuators(model)
    if args.zero_passive_dynamics:
        zero_passive_dynamics(model, dof_addr)

    data = mujoco.MjData(model)
    reset_info = reset_state(model, data, qpos_addr, default_dof_pos, args)
    base_body_id, base_name = body_id(model, ["base", "base_link", "trunk"])
    ee_body_id, ee_site_id, ee_target_name = ee_force_target(model)

    commands = make_commands(args, cfg)
    commands_scale = command_scale(cfg)
    if commands.shape[0] != cfg.commands.num_commands or commands_scale.shape[0] != cfg.commands.num_commands:
        raise RuntimeError("Command vector shape mismatch.")
    force_command_target = commands[9:15].copy()
    force_pulse_controller = ForcePulseController(args.key_force_duration)
    current_force_state = {
        "schedule_scale": force_schedule_scale(0.0, args),
        "keyboard": np.zeros(6, dtype=np.float32),
    }
    commands[9:15] = current_force_state["schedule_scale"] * force_command_target
    base_command_target = clamp_base_command(commands[:3].copy(), cfg)
    commands[:3] = base_command_target
    ee_command_target = clamp_ee_command(commands[3:6].copy(), cfg)
    pending_base_events = deque()
    pending_ee_events = deque()
    pending_force_events = deque()
    ee_keyboard_takeover = {"value": False}

    device = torch.device(args.device)
    policy = None if args.zero_actions else make_policy(cfg, train_cfg, checkpoint, device, args.verbose_policy)
    obs_history = deque(
        [np.zeros(cfg.env.num_single_obs, dtype=np.float32) for _ in range(cfg.env.frame_stack)],
        maxlen=cfg.env.frame_stack,
    )
    last_actions = np.zeros(cfg.env.num_actions, dtype=np.float32)
    filtered_actions = np.zeros(cfg.env.num_actions, dtype=np.float32)
    gait_phase = 0.0

    control_dt = float(cfg.sim.dt * cfg.control.decimation)
    physics_dt = float(model.opt.timestep)
    substeps = max(1, int(round(control_dt / physics_dt)))
    effective_control_dt = substeps * physics_dt
    if abs(effective_control_dt - control_dt) > 1e-9:
        raise RuntimeError(f"control_dt={control_dt} is not an integer multiple of physics_dt={physics_dt}")

    print_startup(
        args,
        cfg,
        checkpoint,
        model,
        patched_links,
        joint_names,
        torque_limits,
        reset_info,
        base_name,
        ee_target_name,
        force_command_target,
    )
    print_keyboard_help(args)
    if (args.ee_command_keys or args.base_command_keys or args.force_command_keys) and not args.viewer:
        print("WARNING: keyboard control flags need --viewer to receive keyboard input.")

    viewer_ctx = None
    if args.viewer:
        mujoco_viewer = __import__("mujoco.viewer").viewer

        def key_callback(key: int):
            if args.force_command_keys:
                force_event = force_command_event_from_key(key, args)
                if force_event is not None:
                    pending_force_events.append(force_event)
                    return
            if args.ee_command_keys:
                ee_event = ee_command_event_from_key(key, args)
                if ee_event is not None:
                    pending_ee_events.append(ee_event)
                    return
            if args.base_command_keys:
                base_event = base_command_event_from_key(key, args)
                if base_event is not None:
                    pending_base_events.append(base_event)
                    return
            if key in (ord("h"), ord("H")):
                print_keyboard_help(args)

        viewer_ctx = mujoco_viewer.launch_passive(
            model,
            data,
            key_callback=key_callback
            if (args.ee_command_keys or args.base_command_keys or args.force_command_keys)
            else None,
        )

    def update_force_commands(elapsed_s: float):
        current_force_state["schedule_scale"] = force_schedule_scale(elapsed_s, args)
        current_force_state["keyboard"] = force_pulse_controller.current(elapsed_s)
        commands[9:15] = (
            current_force_state["schedule_scale"] * force_command_target
            + current_force_state["keyboard"]
        )

    def append_obs(step_idx: int):
        elapsed_s = step_idx * control_dt
        while pending_base_events:
            event_name, event_mode, event_value = pending_base_events.popleft()
            if event_mode == "delta":
                base_command_target[:] = clamp_base_command(base_command_target + event_value, cfg)
            elif event_mode == "set":
                base_command_target[:] = clamp_base_command(event_value, cfg)
            else:
                raise RuntimeError(f"Unknown base command event mode: {event_mode}")
            print(
                "base_command_target: "
                f"{event_name} "
                f"(vx={base_command_target[0]:+.3f}, "
                f"vy={base_command_target[1]:+.3f}, "
                f"yaw={base_command_target[2]:+.3f})"
            )
        if args.base_command_keys:
            commands[:3] = slew_base_command(commands[:3], base_command_target, args, control_dt)
        while pending_ee_events:
            event_name, event_mode, event_value = pending_ee_events.popleft()
            ee_keyboard_takeover["value"] = True
            if event_mode == "delta":
                ee_command_target[:] = clamp_ee_command(ee_command_target + event_value, cfg)
            elif event_mode == "set":
                ee_command_target[:] = clamp_ee_command(event_value, cfg)
            else:
                raise RuntimeError(f"Unknown EE command event mode: {event_mode}")
            print(
                "ee_command_target: "
                f"{event_name} "
                f"(r={ee_command_target[0]:.3f}, "
                f"pitch={ee_command_target[1]:+.3f}, "
                f"yaw={ee_command_target[2]:+.3f})"
            )
        if args.ee_command_keys:
            if args.initial_ee_traj and not ee_keyboard_takeover["value"]:
                update_ee_command(commands, args, elapsed_s)
                ee_command_target[:] = clamp_ee_command(commands[3:6].copy(), cfg)
            else:
                commands[3:6] = slew_ee_command(commands[3:6], ee_command_target, args, control_dt)
        else:
            update_ee_command(commands, args, elapsed_s)
        while pending_force_events:
            event_name, event_force = pending_force_events.popleft()
            force_pulse_controller.trigger(event_force, elapsed_s)
            print(
                "force_pulse: "
                f"{event_name} "
                f"ee={np.round(event_force[:3], 3).tolist()} "
                f"base={np.round(event_force[3:], 3).tolist()} "
                f"duration={args.key_force_duration:.2f}s"
            )
        update_force_commands(elapsed_s)
        obs = build_single_obs(
            model,
            data,
            cfg,
            qpos_addr,
            dof_addr,
            base_body_id,
            default_dof_pos,
            last_actions,
            gait_phase,
            commands,
            commands_scale,
        )
        obs_history.append(obs)
        return obs

    def step_physics(actions: np.ndarray):
        nonlocal last_actions, gait_phase
        torques = np.zeros(NUM_CONTROLLED, dtype=np.float32)
        for _ in range(substeps):
            if args.control_mode == "mjcf-position":
                apply_mjcf_position_targets(model, data, actuator_ids, default_dof_pos, actions, cfg)
            else:
                torques = apply_pd(
                    data,
                    qpos_addr,
                    dof_addr,
                    p_gains,
                    d_gains,
                    default_dof_pos,
                    torque_limits,
                    actions,
                    cfg,
                )
            if args.apply_command_forces:
                apply_command_forces(model, data, commands, base_body_id, ee_body_id, ee_site_id)
            mujoco.mj_step(model, data)
            if args.control_mode == "mjcf-position":
                torques = data.actuator_force[actuator_ids].astype(np.float32)
        last_actions = actions.copy()
        if walking_command(commands, cfg):
            gait_phase = (gait_phase + control_dt / cfg.rewards.cycle_time) % 1.0
        else:
            gait_phase = 0.0
        return torques

    def policy_step(step_idx: int):
        nonlocal filtered_actions
        append_obs(step_idx)
        obs_np = np.stack(obs_history, axis=0).reshape(1, -1)
        if obs_np.shape[1] != cfg.env.num_observations:
            raise RuntimeError(f"Expected stacked obs dim {cfg.env.num_observations}, got {obs_np.shape[1]}")

        if args.zero_actions:
            actions = np.zeros(cfg.env.num_actions, dtype=np.float32)
        else:
            obs_tensor = torch.from_numpy(obs_np).to(device)
            with torch.no_grad():
                policy_info = {}
                actions_tensor = policy.act_student(obs_tensor, policy_info=policy_info)
            actions = actions_tensor.detach().cpu().numpy().reshape(-1).astype(np.float32)

        actions = np.clip(actions, -cfg.normalization.clip_actions, cfg.normalization.clip_actions)
        if args.action_clip is not None:
            actions = np.clip(actions, -args.action_clip, args.action_clip)
        alpha = float(np.clip(args.action_filter, 0.0, 1.0))
        filtered_actions = alpha * actions + (1.0 - alpha) * filtered_actions
        return step_physics(filtered_actions.astype(np.float32))

    min_base_z = float("inf")
    max_abs_roll = 0.0
    max_abs_pitch = 0.0
    max_abs_action = 0.0
    max_abs_torque = 0.0
    ever_fallen = False
    final_step = 0

    try:
        for warmup_step in range(max(0, args.warmup_zero_steps)):
            append_obs(warmup_step)
            step_physics(np.zeros(cfg.env.num_actions, dtype=np.float32))

        if args.history_init == "repeat":
            first = append_obs(max(0, args.warmup_zero_steps))
            obs_history.clear()
            for _ in range(cfg.env.frame_stack):
                obs_history.append(first.copy())

        for step in range(args.steps):
            final_step = step
            start_time = time.time()
            torques = policy_step(step)

            base_rpy = quat_wxyz_to_euler_xyz(data.xquat[base_body_id])
            base_z = float(data.xpos[base_body_id, 2])
            base_lin_vel, base_ang_vel = base_velocities_in_base_frame(model, data, base_body_id)
            min_base_z = min(min_base_z, base_z)
            max_abs_roll = max(max_abs_roll, abs(float(base_rpy[0])))
            max_abs_pitch = max(max_abs_pitch, abs(float(base_rpy[1])))
            max_abs_action = max(max_abs_action, float(np.max(np.abs(last_actions))))
            max_abs_torque = max(max_abs_torque, float(np.max(np.abs(torques))))

            fallen = base_z < 0.18 or abs(float(base_rpy[0])) > 1.0 or abs(float(base_rpy[1])) > 1.0
            first_fall = fallen and not ever_fallen
            ever_fallen = ever_fallen or fallen

            if args.print_every > 0 and (step % args.print_every == 0 or first_fall or step == args.steps - 1):
                print(
                    f"step={step:05d} z={base_z:.3f} "
                    f"rpy=({base_rpy[0]:+.3f},{base_rpy[1]:+.3f},{base_rpy[2]:+.3f}) "
                    f"v=({base_lin_vel[0]:+.3f},{base_lin_vel[1]:+.3f},{base_lin_vel[2]:+.3f}) "
                    f"w=({base_ang_vel[0]:+.3f},{base_ang_vel[1]:+.3f},{base_ang_vel[2]:+.3f}) "
                    f"action_max={np.max(np.abs(last_actions)):.3f} torque_max={np.max(np.abs(torques)):.2f}"
                )
                if np.any(force_command_target) or args.force_command_keys or np.any(commands[9:15]):
                    print(
                        "  force "
                        f"scale={current_force_state['schedule_scale']:.3f} "
                        f"key_ee={np.round(current_force_state['keyboard'][:3], 3).tolist()} "
                        f"key_base={np.round(current_force_state['keyboard'][3:], 3).tolist()} "
                        f"ee={np.round(commands[9:12], 3).tolist()} "
                        f"base={np.round(commands[12:15], 3).tolist()} "
                        f"applied={args.apply_command_forces}"
                    )
                if args.ee_command_keys:
                    print(
                        "  ee_command "
                        f"current={np.round(commands[3:6], 3).tolist()} "
                        f"target={np.round(ee_command_target, 3).tolist()}"
                    )
                if args.debug:
                    print(
                        "  state "
                        f"feet={np.round(foot_bottoms(model, data), 4).tolist()} "
                        f"com={np.round(model_com(model, data), 4).tolist()} "
                        f"support_margin_xy={support_margin_xy(model, data):+.4f}"
                    )
                if args.debug_contacts:
                    print(f"  contacts n={data.ncon} {contact_summary(model, data)}")
                if args.debug_torques:
                    print("  torques " + " ".join(f"{name}={torque:+.2f}" for name, torque in zip(joint_names, torques)))

            if viewer_ctx is not None:
                viewer_ctx.sync()
                if not viewer_ctx.is_running():
                    break
            if fallen and args.fail_on_fall:
                break
            if args.realtime:
                time.sleep(max(0.0, control_dt - (time.time() - start_time)))
    finally:
        if viewer_ctx is not None:
            viewer_ctx.close()

    base_pos = data.xpos[base_body_id].copy()
    print(
        "summary: "
        f"steps={final_step + 1}, fallen={ever_fallen}, "
        f"base_pos=({base_pos[0]:.3f},{base_pos[1]:.3f},{base_pos[2]:.3f}), "
        f"min_z={min_base_z:.3f}, max_abs_roll={max_abs_roll:.3f}, max_abs_pitch={max_abs_pitch:.3f}, "
        f"max_abs_action={max_abs_action:.3f}, max_abs_torque={max_abs_torque:.3f}"
    )
    if ever_fallen and args.fail_on_fall:
        raise SystemExit(2)


if __name__ == "__main__":
    run(parse_args())
