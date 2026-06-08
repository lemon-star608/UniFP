"""Minimal MuJoCo sim2sim runner for the go2arm_pos_force policy.

The runner keeps the sim2sim contract strict:

* the MJCF joint order must match training
* the actor observation layout is reproduced exactly
* policy actions are position targets for the MJCF actuators
* base, EE target, and force commands are driven by keyboard input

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
LOG_ROOT = ROOT / "logs/go2arm_pos_force"

GLFW_KEY_LEFT = 263
GLFW_KEY_RIGHT = 262
GLFW_KEY_DOWN = 264
GLFW_KEY_UP = 265

BASE_CMD_STEP = 0.1
YAW_CMD_STEP = 0.1
BASE_CMD_SLEW_LIN = 0.6
BASE_CMD_SLEW_YAW = 1.0

EE_RADIUS_STEP = 0.02
EE_ANGLE_STEP = 0.05
EE_SLEW_RADIUS = 0.25
EE_SLEW_ANGLE = 0.8

KEY_FORCE_DURATION = 1.0
WARMUP_ZERO_STEPS = 1
FLOOR_TEXTURE = "sim2sim_blue_white_checker_tex"
FLOOR_MATERIAL = "sim2sim_blue_white_checker"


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


def ee_home_command(cfg) -> np.ndarray:
    return np.array(cfg.goal_ee.ranges.init_pos_start, dtype=np.float32)


def make_commands(cfg) -> np.ndarray:
    commands = np.zeros(cfg.commands.num_commands, dtype=np.float32)
    commands[3:6] = ee_home_command(cfg)
    return commands


def clamp_base_command(command: np.ndarray, cfg) -> np.ndarray:
    lower = np.array(
        [
            cfg.commands.ranges.lin_vel_x[0],
            cfg.commands.ranges.lin_vel_y[0],
            cfg.commands.ranges.ang_vel_yaw[0],
        ],
        dtype=np.float32,
    )
    upper = np.array(
        [
            cfg.commands.ranges.lin_vel_x[1],
            cfg.commands.ranges.lin_vel_y[1],
            cfg.commands.ranges.ang_vel_yaw[1],
        ],
        dtype=np.float32,
    )
    return np.clip(command.astype(np.float32), lower, upper)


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


def slew(current: np.ndarray, target: np.ndarray, rates: np.ndarray, control_dt: float) -> np.ndarray:
    max_delta = rates.astype(np.float32) * float(control_dt)
    delta = np.clip(target.astype(np.float32) - current.astype(np.float32), -max_delta, max_delta)
    return current.astype(np.float32) + delta


def base_command_event_from_key(key: int) -> tuple[str, str, np.ndarray] | None:
    delta_map = {
        ord("w"): ("vx+", [BASE_CMD_STEP, 0.0, 0.0]),
        ord("W"): ("vx+", [BASE_CMD_STEP, 0.0, 0.0]),
        ord("s"): ("vx-", [-BASE_CMD_STEP, 0.0, 0.0]),
        ord("S"): ("vx-", [-BASE_CMD_STEP, 0.0, 0.0]),
        ord("a"): ("vy+", [0.0, BASE_CMD_STEP, 0.0]),
        ord("A"): ("vy+", [0.0, BASE_CMD_STEP, 0.0]),
        ord("d"): ("vy-", [0.0, -BASE_CMD_STEP, 0.0]),
        ord("D"): ("vy-", [0.0, -BASE_CMD_STEP, 0.0]),
        ord("q"): ("yaw+", [0.0, 0.0, YAW_CMD_STEP]),
        ord("Q"): ("yaw+", [0.0, 0.0, YAW_CMD_STEP]),
        ord("e"): ("yaw-", [0.0, 0.0, -YAW_CMD_STEP]),
        ord("E"): ("yaw-", [0.0, 0.0, -YAW_CMD_STEP]),
    }
    set_map = {
        ord("x"): ("stop", [0.0, 0.0, 0.0]),
        ord("X"): ("stop", [0.0, 0.0, 0.0]),
    }
    if key in delta_map:
        name, command = delta_map[key]
        return name, "delta", np.array(command, dtype=np.float32)
    if key in set_map:
        name, command = set_map[key]
        return name, "set", np.array(command, dtype=np.float32)
    return None


def ee_command_event_from_key(key: int, cfg) -> tuple[str, str, np.ndarray] | None:
    delta_map = {
        ord("i"): ("radius+", [EE_RADIUS_STEP, 0.0, 0.0]),
        ord("I"): ("radius+", [EE_RADIUS_STEP, 0.0, 0.0]),
        ord("k"): ("radius-", [-EE_RADIUS_STEP, 0.0, 0.0]),
        ord("K"): ("radius-", [-EE_RADIUS_STEP, 0.0, 0.0]),
        ord("u"): ("pitch+", [0.0, EE_ANGLE_STEP, 0.0]),
        ord("U"): ("pitch+", [0.0, EE_ANGLE_STEP, 0.0]),
        ord("o"): ("pitch-", [0.0, -EE_ANGLE_STEP, 0.0]),
        ord("O"): ("pitch-", [0.0, -EE_ANGLE_STEP, 0.0]),
        ord("j"): ("yaw+", [0.0, 0.0, EE_ANGLE_STEP]),
        ord("J"): ("yaw+", [0.0, 0.0, EE_ANGLE_STEP]),
        ord("l"): ("yaw-", [0.0, 0.0, -EE_ANGLE_STEP]),
        ord("L"): ("yaw-", [0.0, 0.0, -EE_ANGLE_STEP]),
    }
    set_map = {
        ord("m"): ("home", ee_home_command(cfg)),
        ord("M"): ("home", ee_home_command(cfg)),
    }
    if key in delta_map:
        name, command = delta_map[key]
        return name, "delta", np.array(command, dtype=np.float32)
    if key in set_map:
        name, command = set_map[key]
        return name, "set", np.array(command, dtype=np.float32)
    return None


def force_command_event_from_key(key: int, base_force: float, ee_force: float) -> tuple[str, np.ndarray] | None:
    force_map = {
        GLFW_KEY_UP: ("base_x+", [0.0, 0.0, 0.0, base_force, 0.0, 0.0]),
        GLFW_KEY_DOWN: ("base_x-", [0.0, 0.0, 0.0, -base_force, 0.0, 0.0]),
        GLFW_KEY_LEFT: ("base_y+", [0.0, 0.0, 0.0, 0.0, base_force, 0.0]),
        GLFW_KEY_RIGHT: ("base_y-", [0.0, 0.0, 0.0, 0.0, -base_force, 0.0]),
        ord("f"): ("ee_x+", [ee_force, 0.0, 0.0, 0.0, 0.0, 0.0]),
        ord("F"): ("ee_x+", [ee_force, 0.0, 0.0, 0.0, 0.0, 0.0]),
        ord("v"): ("ee_z-", [0.0, 0.0, -ee_force, 0.0, 0.0, 0.0]),
        ord("V"): ("ee_z-", [0.0, 0.0, -ee_force, 0.0, 0.0, 0.0]),
    }
    if key not in force_map:
        return None
    name, force = force_map[key]
    return name, np.array(force, dtype=np.float32)


class ForcePulseController:
    def __init__(self, duration_s: float):
        self.duration_s = max(0.0, float(duration_s))
        self.active: dict[str, tuple[float, np.ndarray]] = {}

    def trigger(self, name: str, force: np.ndarray, elapsed_s: float):
        self.active[name] = (float(elapsed_s) + self.duration_s, force.astype(np.float32))

    def current(self, elapsed_s: float) -> np.ndarray:
        force = np.zeros(6, dtype=np.float32)
        expired = []
        for name, (end_s, active_force) in self.active.items():
            if float(elapsed_s) < end_s:
                force += active_force
            else:
                expired.append(name)
        for name in expired:
            del self.active[name]
        return force


def print_keyboard_help(base_force: float, ee_force: float):
    print(
        "base keys: W/S vx, A/D vy, Q/E yaw, X stop "
        f"(step lin={BASE_CMD_STEP:.2f}, yaw={YAW_CMD_STEP:.2f})"
    )
    print(
        "ee keys: I/K radius, U/O pitch, J/L yaw, M home "
        f"(step radius={EE_RADIUS_STEP:.2f}, angle={EE_ANGLE_STEP:.2f})"
    )
    print(
        "external force keys: ArrowUp/Down base Fx, ArrowLeft/Right base Fy, F EE Fx, V EE Fz- "
        f"(base={base_force:.1f}N, ee={ee_force:.1f}N, duration={KEY_FORCE_DURATION:.2f}s)"
    )
    print("  h: print this help")


def ensure_child(root: ET.Element, tag: str) -> ET.Element:
    child = root.find(tag)
    if child is None:
        child = ET.SubElement(root, tag)
    return child


def remove_named_children(parent: ET.Element, tag: str, names: set[str]):
    for child in list(parent):
        if child.tag == tag and child.attrib.get("name") in names:
            parent.remove(child)


def add_checker_floor_xml(model_path: Path, cfg, output_path: Path):
    tree = ET.parse(model_path)
    root = tree.getroot()
    asset = ensure_child(root, "asset")
    worldbody = ensure_child(root, "worldbody")
    remove_named_children(asset, "texture", {FLOOR_TEXTURE})
    remove_named_children(asset, "material", {FLOOR_MATERIAL})
    remove_named_children(worldbody, "geom", {"floor", "floor_back"})

    ET.SubElement(
        asset,
        "texture",
        {
            "name": FLOOR_TEXTURE,
            "type": "2d",
            "builtin": "checker",
            "rgb1": "1 1 1",
            "rgb2": "0.05 0.32 1",
            "width": "512",
            "height": "512",
            "mark": "edge",
            "markrgb": "0.85 0.92 1",
        },
    )
    ET.SubElement(
        asset,
        "material",
        {
            "name": FLOOR_MATERIAL,
            "texture": FLOOR_TEXTURE,
            "texrepeat": "18 18",
            "texuniform": "true",
            "rgba": "1 1 1 1",
            "specular": "0.15",
            "shininess": "0.25",
        },
    )

    floor_attrs = {
        "name": "floor",
        "type": "plane",
        "size": "50 50 0.05",
        "material": FLOOR_MATERIAL,
        "friction": f"{float(cfg.terrain.static_friction)} 0.005 0.0001",
        "contype": "2",
        "conaffinity": "1",
    }
    floor_back_attrs = {
        "name": "floor_back",
        "type": "plane",
        "pos": "0 0 -0.001",
        "quat": "0 1 0 0",
        "size": "50 50 0.05",
        "material": FLOOR_MATERIAL,
        "contype": "0",
        "conaffinity": "0",
        "group": "2",
    }
    ET.SubElement(worldbody, "geom", floor_attrs)
    ET.SubElement(worldbody, "geom", floor_back_attrs)
    tree.write(output_path, encoding="utf-8", xml_declaration=True)


def apply_contact_params(model, cfg):
    for geom_id in range(model.ngeom):
        model.geom_friction[geom_id] = [float(cfg.terrain.static_friction), 0.005, 0.0001]
        model.geom_margin[geom_id] = float(cfg.sim.physx.contact_offset)
        model.geom_gap[geom_id] = 0.0
        model.geom_condim[geom_id] = 3
        model.geom_solref[geom_id] = [0.02, 1.0]
        model.geom_solimp[geom_id] = [0.9, 0.95, 0.001, 0.5, 2.0]


def build_model(model_path: Path, cfg) -> mujoco.MjModel:
    if model_path.suffix.lower() != ".xml":
        raise ValueError(f"Clean sim2sim expects an MJCF XML model, got {model_path}")

    with tempfile.TemporaryDirectory(prefix="go2arm_sim2sim_") as tmpdir:
        patched_path = Path(tmpdir) / "go2arm_checker_floor.xml"
        add_checker_floor_xml(model_path, cfg, patched_path)
        model = mujoco.MjModel.from_xml_path(str(patched_path))
    model.opt.timestep = float(cfg.sim.dt * 0.5)
    model.opt.gravity[:] = np.asarray(cfg.sim.gravity, dtype=np.float64)
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
    apply_contact_params(model, cfg)
    return model


def movable_joint_names(model) -> list[str]:
    names = []
    for joint_id_ in range(model.njnt):
        if model.jnt_type[joint_id_] == mujoco.mjtJoint.mjJNT_FREE:
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id_)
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


def make_default_dof_pos(joint_names: list[str], cfg) -> np.ndarray:
    missing = [name for name in joint_names if name not in cfg.init_state.default_joint_angles]
    if missing:
        raise KeyError(f"Missing default joint angles for {missing}")
    return np.array([cfg.init_state.default_joint_angles[name] for name in joint_names], dtype=np.float32)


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
    base_rpy = quat_wxyz_to_euler_xyz(data.xquat[base_body_id].copy())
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


def make_action_scales(joint_names: list[str], cfg) -> np.ndarray:
    scales = np.full(len(joint_names), float(cfg.control.action_scale), dtype=np.float32)
    for i, joint_name in enumerate(joint_names):
        for key, scale in getattr(cfg.control, "action_scale_overrides", {}).items():
            if key in joint_name:
                scales[i] = float(scale)
                break
    return scales


def action_to_position_targets(default_dof_pos: np.ndarray, actions: np.ndarray, action_scales: np.ndarray) -> np.ndarray:
    return default_dof_pos + actions * action_scales


def apply_mjcf_position_targets(
    model,
    data,
    actuator_ids: np.ndarray,
    default_dof_pos: np.ndarray,
    action_scales: np.ndarray,
    actions: np.ndarray,
    cfg,
) -> np.ndarray:
    targets = action_to_position_targets(default_dof_pos, actions, action_scales)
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


def apply_external_forces(model, data, force_command: np.ndarray, base_body_id: int, ee_body_id: int, ee_site_id: int):
    zero_torque = np.zeros(3, dtype=np.float64)
    base_quat = data.xquat[base_body_id]
    ee_force = rotate_yaw_frame_to_world(force_command[:3].astype(np.float64), base_quat)
    base_force = rotate_yaw_frame_to_world(force_command[3:].astype(np.float64), base_quat)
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


def reset_state(model, data, qpos_addr: np.ndarray, default_dof_pos: np.ndarray, cfg) -> dict[str, object]:
    free_qpos = freejoint_qpos_addr(model)
    data.qpos[:] = 0.0
    data.qvel[:] = 0.0
    data.qpos[free_qpos : free_qpos + 3] = [0.0, 0.0, float(cfg.init_state.pos[2])]
    data.qpos[free_qpos + 3 : free_qpos + 7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[qpos_addr] = default_dof_pos
    mujoco.mj_forward(model, data)
    data.qpos[free_qpos + 2] += -float(foot_bottoms(model, data).min())
    mujoco.mj_forward(model, data)
    return {
        "base_z": float(data.qpos[free_qpos + 2]),
        "foot_bottoms": foot_bottoms(model, data).copy(),
        "com": model_com(model, data).copy(),
        "support_margin_xy": support_margin_xy(model, data),
    }


def make_policy(cfg, train_cfg, checkpoint: Path, device: torch.device):
    with contextlib.redirect_stdout(io.StringIO()):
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
    joint_names,
    actuator_limits,
    action_scales,
    reset_info,
    base_name: str,
    ee_target_name: str,
    base_force: float,
    ee_force: float,
):
    control_dt = cfg.sim.dt * cfg.control.decimation
    print("script: clean go2arm MuJoCo sim2sim")
    print(f"checkpoint: {checkpoint}")
    print(f"model: {args.model}")
    print(f"base_body: {base_name}")
    print(f"ee_force_target: {ee_target_name}")
    print(f"joints({len(joint_names)}): {joint_names}")
    print(f"actuator_force_limits: {actuator_limits.tolist()}")
    print(f"action_scales: {action_scales.tolist()}")
    print(
        f"timing: cfg_sim_dt={cfg.sim.dt}, physics_dt={model.opt.timestep}, "
        f"control_dt={control_dt}, substeps={int(round(control_dt / model.opt.timestep))}"
    )
    print(
        "fixed_options: "
        f"control=mjcf-position, actuators=xml, passive=kept, self_collisions=xml, "
        f"floor=enabled, contact_margin={cfg.sim.physx.contact_offset}"
    )
    print(f"keyboard_external_force: base={base_force:.1f}N, ee={ee_force:.1f}N, duration={KEY_FORCE_DURATION:.2f}s")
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
    if cfg.env.num_single_obs != 76 or cfg.env.num_actions != NUM_CONTROLLED:
        raise RuntimeError(
            f"Unexpected cfg dims: num_single_obs={cfg.env.num_single_obs}, num_actions={cfg.env.num_actions}"
        )

    checkpoint = args.checkpoint or latest_checkpoint(args.load_run, args.checkpoint_iter)
    checkpoint = checkpoint.resolve()

    model = build_model(args.model.resolve(), cfg)
    joint_names = movable_joint_names(model)
    if joint_names[:NUM_CONTROLLED] != CONTROLLED_JOINTS:
        raise RuntimeError(f"MuJoCo joint order mismatch. got={joint_names[:NUM_CONTROLLED]} expected={CONTROLLED_JOINTS}")

    joint_names = joint_names[:NUM_CONTROLLED]
    joint_ids = [joint_id(model, name) for name in joint_names]
    qpos_addr = np.array([model.jnt_qposadr[jid] for jid in joint_ids], dtype=np.int32)
    dof_addr = np.array([model.jnt_dofadr[jid] for jid in joint_ids], dtype=np.int32)
    actuator_ids = actuator_ids_for_joints(model, joint_ids, joint_names)
    default_dof_pos = make_default_dof_pos(joint_names, cfg)
    action_scales = make_action_scales(joint_names, cfg)
    actuator_limits = actuator_force_limits(model, actuator_ids)

    data = mujoco.MjData(model)
    reset_info = reset_state(model, data, qpos_addr, default_dof_pos, cfg)
    base_body_id, base_name = body_id(model, ["base", "base_link", "trunk"])
    ee_body_id, ee_site_id, ee_target_name = ee_force_target(model)

    commands = make_commands(cfg)
    commands_scale = command_scale(cfg)
    if commands.shape[0] != cfg.commands.num_commands or commands_scale.shape[0] != cfg.commands.num_commands:
        raise RuntimeError("Command vector shape mismatch.")

    base_command_target = clamp_base_command(commands[:3].copy(), cfg)
    ee_command_target = clamp_ee_command(commands[3:6].copy(), cfg)
    base_force_magnitude = abs(float(cfg.commands.max_push_force_xyz_base_ext[1]))
    ee_force_magnitude = abs(float(cfg.commands.max_push_force_xyz_gripper_ext[1]))
    force_pulse_controller = ForcePulseController(KEY_FORCE_DURATION)
    current_force = np.zeros(6, dtype=np.float32)

    pending_base_events = deque()
    pending_ee_events = deque()
    pending_force_events = deque()

    device = torch.device(args.device)
    policy = make_policy(cfg, train_cfg, checkpoint, device)
    obs_history = deque(
        [np.zeros(cfg.env.num_single_obs, dtype=np.float32) for _ in range(cfg.env.frame_stack)],
        maxlen=cfg.env.frame_stack,
    )
    last_actions = np.zeros(cfg.env.num_actions, dtype=np.float32)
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
        joint_names,
        actuator_limits,
        action_scales,
        reset_info,
        base_name,
        ee_target_name,
        base_force_magnitude,
        ee_force_magnitude,
    )
    print_keyboard_help(base_force_magnitude, ee_force_magnitude)

    viewer_ctx = None
    if args.viewer:
        mujoco_viewer = __import__("mujoco.viewer").viewer

        def key_callback(key: int):
            force_event = force_command_event_from_key(key, base_force_magnitude, ee_force_magnitude)
            if force_event is not None:
                pending_force_events.append(force_event)
                return
            ee_event = ee_command_event_from_key(key, cfg)
            if ee_event is not None:
                pending_ee_events.append(ee_event)
                return
            base_event = base_command_event_from_key(key)
            if base_event is not None:
                pending_base_events.append(base_event)
                return
            if key in (ord("h"), ord("H")):
                print_keyboard_help(base_force_magnitude, ee_force_magnitude)

        viewer_ctx = mujoco_viewer.launch_passive(model, data, key_callback=key_callback)

    def update_keyboard_commands(elapsed_s: float):
        nonlocal current_force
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

        while pending_ee_events:
            event_name, event_mode, event_value = pending_ee_events.popleft()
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

        while pending_force_events:
            event_name, event_force = pending_force_events.popleft()
            force_pulse_controller.trigger(event_name, event_force, elapsed_s)
            print(
                "force_pulse: "
                f"{event_name} "
                f"ee={np.round(event_force[:3], 3).tolist()} "
                f"base={np.round(event_force[3:], 3).tolist()} "
                f"duration={KEY_FORCE_DURATION:.2f}s"
            )

        commands[:3] = slew(
            commands[:3],
            base_command_target,
            np.array([BASE_CMD_SLEW_LIN, BASE_CMD_SLEW_LIN, BASE_CMD_SLEW_YAW], dtype=np.float32),
            control_dt,
        )
        commands[3:6] = slew(
            commands[3:6],
            ee_command_target,
            np.array([EE_SLEW_RADIUS, EE_SLEW_ANGLE, EE_SLEW_ANGLE], dtype=np.float32),
            control_dt,
        )
        current_force = force_pulse_controller.current(elapsed_s)
        commands[9:15] = 0.0

    def append_obs(step_idx: int):
        elapsed_s = step_idx * control_dt
        update_keyboard_commands(elapsed_s)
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

    def step_physics(actions: np.ndarray):
        nonlocal last_actions, gait_phase
        torques = np.zeros(NUM_CONTROLLED, dtype=np.float32)
        for _ in range(substeps):
            apply_mjcf_position_targets(model, data, actuator_ids, default_dof_pos, action_scales, actions, cfg)
            if np.any(current_force):
                apply_external_forces(model, data, current_force, base_body_id, ee_body_id, ee_site_id)
            mujoco.mj_step(model, data)
            torques = data.actuator_force[actuator_ids].astype(np.float32)
        last_actions = actions.copy()
        if walking_command(commands, cfg):
            gait_phase = (gait_phase + control_dt / cfg.rewards.cycle_time) % 1.0
        else:
            gait_phase = 0.0
        return torques

    def policy_step(step_idx: int):
        append_obs(step_idx)
        obs_np = np.stack(obs_history, axis=0).reshape(1, -1)
        if obs_np.shape[1] != cfg.env.num_observations:
            raise RuntimeError(f"Expected stacked obs dim {cfg.env.num_observations}, got {obs_np.shape[1]}")

        obs_tensor = torch.from_numpy(obs_np).to(device)
        with torch.no_grad():
            policy_info = {}
            actions_tensor = policy.act_student(obs_tensor, policy_info=policy_info)
        actions = actions_tensor.detach().cpu().numpy().reshape(-1).astype(np.float32)
        actions = np.clip(actions, -cfg.normalization.clip_actions, cfg.normalization.clip_actions)
        return step_physics(actions)

    min_base_z = float("inf")
    max_abs_roll = 0.0
    max_abs_pitch = 0.0
    max_abs_action = 0.0
    max_abs_torque = 0.0
    ever_fallen = False
    final_step = 0

    try:
        for warmup_step in range(WARMUP_ZERO_STEPS):
            append_obs(warmup_step)
            step_physics(np.zeros(cfg.env.num_actions, dtype=np.float32))

        append_obs(WARMUP_ZERO_STEPS)
        first_obs = obs_history[-1].copy()
        obs_history.clear()
        for _ in range(cfg.env.frame_stack):
            obs_history.append(first_obs.copy())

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
                    f"cmd=({commands[0]:+.2f},{commands[1]:+.2f},{commands[2]:+.2f}) "
                    f"ee={np.round(commands[3:6], 3).tolist()} "
                    f"action_max={np.max(np.abs(last_actions)):.3f} torque_max={np.max(np.abs(torques)):.2f}"
                )
                if np.any(current_force):
                    print(
                        "  external_force "
                        f"ee={np.round(current_force[:3], 3).tolist()} "
                        f"base={np.round(current_force[3:], 3).tolist()}"
                    )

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
