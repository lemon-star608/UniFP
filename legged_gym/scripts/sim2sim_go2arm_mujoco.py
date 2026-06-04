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
from pathlib import Path

import mujoco
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from legged_gym.b2_gym_learn.ppo_cse_pf.actor_critic import ActorCritic


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_go2arm_cfg_classes():
    # Avoid importing legged_gym.envs.__init__, which initializes Isaac Gym.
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


Go2ArmPosForceRoughCfg, Go2ArmPosForceRoughCfgPPO = load_go2arm_cfg_classes()


CONTROLLED_ACTION_DOF = 18
EXPECTED_CONTROLLED_JOINT_ORDER = [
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
FOOT_LEG_BODY_NAMES = {"FL_calf", "FR_calf", "RL_calf", "RR_calf", "FL_foot", "FR_foot", "RL_foot", "RR_foot"}
UNILAB_MJCF_MODEL = Path(
    "/root/gpufree-data/benchmark/UniLab/src/unilab/assets/robots/go2_arm/go2_with_arm_mjx_full_collision.xml"
)
DEFAULT_URDF_MODEL = ROOT / "resources/robots/go2arm/go2arm.urdf"


def parse_args():
    parser = argparse.ArgumentParser(description="Run go2arm_pos_force policy in MuJoCo.")
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_URDF_MODEL,
        help="Robot model. Defaults to the training URDF; use --unilab-mjcf for the UniLab MJCF comparison asset.",
    )
    parser.add_argument(
        "--unilab-mjcf",
        action="store_true",
        help="Use UniLab's original Go2+AirBot MJCF instead of the training URDF.",
    )
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to model_*.pt. Defaults to latest go2arm checkpoint.")
    parser.add_argument("--load-run", type=str, default=None, help="Run directory name under logs/go2arm_pos_force.")
    parser.add_argument("--checkpoint-iter", type=int, default=-1, help="Checkpoint iteration inside --load-run. -1 means latest.")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--lin-vel-x", type=float, default=0.25)
    parser.add_argument("--lin-vel-y", type=float, default=0.0)
    parser.add_argument("--ang-vel-yaw", type=float, default=0.0)
    parser.add_argument("--ee-radius", type=float, default=Go2ArmPosForceRoughCfg.goal_ee.ranges.init_pos_start[0])
    parser.add_argument("--ee-pitch", type=float, default=Go2ArmPosForceRoughCfg.goal_ee.ranges.init_pos_start[1])
    parser.add_argument("--ee-yaw", type=float, default=Go2ArmPosForceRoughCfg.goal_ee.ranges.init_pos_start[2])
    parser.add_argument("--ee-target-radius", type=float, default=Go2ArmPosForceRoughCfg.goal_ee.ranges.init_pos_end[0])
    parser.add_argument("--ee-target-pitch", type=float, default=Go2ArmPosForceRoughCfg.goal_ee.ranges.init_pos_end[1])
    parser.add_argument("--ee-target-yaw", type=float, default=Go2ArmPosForceRoughCfg.goal_ee.ranges.init_pos_end[2])
    parser.add_argument("--ee-traj-time", type=float, default=2.0, help="Seconds to interpolate EE spherical command from start to target.")
    parser.add_argument(
        "--ee-roll-cmd",
        type=float,
        default=0.0,
        help="End-effector roll command slot commands[6]. Training currently leaves this at zero.",
    )
    parser.add_argument(
        "--ee-pitch-cmd",
        type=float,
        default=0.0,
        help="End-effector pitch command slot commands[7]. This is separate from --ee-pitch spherical position.",
    )
    parser.add_argument(
        "--ee-yaw-cmd",
        type=float,
        default=0.0,
        help="End-effector yaw command slot commands[8]. This is separate from --ee-yaw spherical position.",
    )
    parser.add_argument("--ee-force-x", type=float, default=0.0, help="End-effector force command x, commands[9].")
    parser.add_argument("--ee-force-y", type=float, default=0.0, help="End-effector force command y, commands[10].")
    parser.add_argument("--ee-force-z", type=float, default=0.0, help="End-effector force command z, commands[11].")
    parser.add_argument("--base-force-x", type=float, default=0.0, help="Base force command x, commands[12].")
    parser.add_argument("--base-force-y", type=float, default=0.0, help="Base force command y, commands[13].")
    parser.add_argument("--base-force-z", type=float, default=0.0, help="Base force command z, commands[14].")
    parser.add_argument("--base-height", type=float, default=Go2ArmPosForceRoughCfg.init_state.pos[2])
    parser.add_argument(
        "--reset-height",
        choices=["auto", "cfg"],
        default="auto",
        help="Reset base height. 'auto' lowers/raises the default pose so foot spheres just touch the MuJoCo floor.",
    )
    parser.add_argument("--print-every", type=int, default=100)
    parser.add_argument("--debug-contacts", action="store_true", help="Print MuJoCo contact geom pairs with distances.")
    parser.add_argument("--debug-torques", action="store_true", help="Print per-joint torques at print intervals.")
    parser.add_argument("--debug-state", action="store_true", help="Print reset foot/COM diagnostics and per-step foot bottoms.")
    parser.add_argument(
        "--enable-self-collisions",
        action="store_true",
        help="Keep robot self-collisions enabled. Default disables them to match the IsaacGym training asset config.",
    )
    parser.add_argument("--viewer", action="store_true", help="Open an interactive MuJoCo viewer.")
    parser.add_argument("--realtime", action="store_true", help="Sleep to match policy/control time.")
    parser.add_argument("--keep-sanitized-urdf", type=Path, default=None, help="Write the sanitized URDF to this path.")
    parser.add_argument("--fail-on-fall", action="store_true")
    parser.add_argument("--zero-actions", action="store_true", help="Bypass policy and hold default action targets.")
    parser.add_argument(
        "--action-clip",
        type=float,
        default=None,
        help="Optional extra policy action clamp before PD. Useful to diagnose MuJoCo-only high-gain chatter.",
    )
    parser.add_argument(
        "--action-filter",
        type=float,
        default=1.0,
        help="Low-pass coefficient for actions: 1.0 disables filtering, 0.2 is strongly smoothed.",
    )
    parser.add_argument("--kp-scale", type=float, default=1.0, help="Scale training P gains in MuJoCo.")
    parser.add_argument("--kd-scale", type=float, default=1.0, help="Scale training D gains in MuJoCo.")
    parser.add_argument(
        "--warmup-zero-steps",
        type=int,
        default=1,
        help="Run this many zero-action policy-rate steps before starting the policy, matching IsaacGym reset().",
    )
    parser.add_argument(
        "--history-init",
        choices=["zeros", "repeat"],
        default="zeros",
        help="Initialize the frame stack with zeros like training reset(), or repeat the first current observation for MuJoCo stability tests.",
    )
    parser.add_argument("--verbose-policy", action="store_true", help="Print actor-critic network architecture at startup.")
    parser.add_argument(
        "--keep-mjcf-actuators",
        action="store_true",
        help="Keep MJCF actuators active. Default disables them and applies training-style PD through qfrc_applied.",
    )
    parser.add_argument(
        "--zero-passive-dynamics",
        action="store_true",
        help="Zero MJCF joint armature/damping/frictionloss on controlled joints. Default keeps UniLab MJCF passive dynamics.",
    )
    parser.add_argument(
        "--torque-limits-from",
        choices=["training", "model"],
        default="training",
        help="Use training URDF effort limits by default, or MuJoCo model actuator force ranges.",
    )
    parser.add_argument("--base-body", type=str, default=None, help="MuJoCo floating base body name. Defaults to auto-detect.")
    parser.add_argument(
        "--terrain",
        choices=["flat", "none"],
        default="flat",
        help="MuJoCo terrain type. 'flat' adds a plane floor; rough IsaacGym terrain is not exported here.",
    )
    parser.add_argument("--no-floor", action="store_true", help="Alias for --terrain none.")
    parser.add_argument("--floor-size", type=float, default=50.0, help="Rendered half-size of the added MuJoCo flat plane.")
    parser.add_argument("--floor-friction", type=float, default=None, help="Sliding friction for the added flat plane. Defaults to cfg terrain friction.")
    parser.add_argument(
        "--contact-margin",
        type=float,
        default=Go2ArmPosForceRoughCfg.sim.physx.contact_offset,
        help="MuJoCo geom contact margin for robot/floor contacts. Defaults to IsaacGym contact_offset.",
    )
    parser.add_argument(
        "--physics-dt",
        type=float,
        default=None,
        help="MuJoCo internal timestep. Defaults to training sim dt; smaller values keep the policy dt unchanged but substep the PD loop.",
    )
    parser.add_argument(
        "--integrator",
        choices=["euler", "implicitfast", "implicit", "rk4"],
        default="euler",
        help="MuJoCo integrator.",
    )
    parser.add_argument(
        "--floor-style",
        choices=["checker", "solid"],
        default="checker",
        help="Visual style for the flat plane floor.",
    )
    parser.add_argument("--floor-rgba", type=float, nargs=4, default=[0.28, 0.30, 0.32, 1.0], help="RGBA color for solid flat plane fallback.")
    return parser.parse_args()


def latest_checkpoint(load_run=None, checkpoint_iter=-1):
    log_root = ROOT / "logs/go2arm_pos_force"
    if load_run:
        run_dir = log_root / load_run
    else:
        run_dirs = [p for p in log_root.iterdir() if p.is_dir() and p.name != "exported"]
        if not run_dirs:
            raise FileNotFoundError(f"No run directories under {log_root}")
        run_dir = max(run_dirs, key=lambda p: p.stat().st_mtime)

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


def sanitize_urdf_for_mujoco(src, dst):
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
        ixx = float(inertia_el.attrib.get("ixx", "0"))
        ixy = float(inertia_el.attrib.get("ixy", "0"))
        ixz = float(inertia_el.attrib.get("ixz", "0"))
        iyy = float(inertia_el.attrib.get("iyy", "0"))
        iyz = float(inertia_el.attrib.get("iyz", "0"))
        izz = float(inertia_el.attrib.get("izz", "0"))
        inertia = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]], dtype=np.float64)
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


def model_is_urdf(model_path):
    return model_path.suffix.lower() == ".urdf"


def worldbody_has_geom(spec, name):
    geom = spec.worldbody.first_geom()
    while geom is not None:
        if geom.name == name:
            return geom
        geom = geom.next_geom()
    return None


def iter_body_geoms(body):
    geom = body.first_geom()
    while geom is not None:
        yield geom
        geom = body.next_geom(geom)

    child = body.first_body()
    while child is not None:
        yield from iter_body_geoms(child)
        child = body.next_body(child)


def add_checker_visual_tiles(spec, floor_size):
    tile_half = 0.5
    tile_half_height = 0.0002
    visual_half_extent = min(float(floor_size), 12.0)
    tile_count = int(max(4, np.ceil(visual_half_extent / tile_half)))
    start = -tile_count * tile_half
    colors = ([0.93, 0.97, 1.0, 1.0], [0.05, 0.24, 0.72, 1.0])
    for side, z in (("top", tile_half_height * 2.0), ("bottom", -tile_half_height * 2.0)):
        for ix in range(tile_count * 2):
            for iy in range(tile_count * 2):
                tile = spec.worldbody.add_geom()
                tile.name = f"floor_checker_{side}_{ix}_{iy}"
                tile.type = mujoco.mjtGeom.mjGEOM_BOX
                tile.size = [tile_half, tile_half, tile_half_height]
                tile.pos = [start + (ix + 0.5) * tile_half * 2.0, start + (iy + 0.5) * tile_half * 2.0, z]
                tile.rgba = colors[(ix + iy) % 2]
                tile.contype = 0
                tile.conaffinity = 0
                tile.group = 2


def add_floor_if_missing(spec, cfg, floor_size, floor_friction, floor_rgba, floor_style):
    floor = worldbody_has_geom(spec, "floor")
    if floor is None:
        floor = spec.worldbody.add_geom()
        floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [float(floor_size), float(floor_size), 0.05]
    floor.contype = 2
    floor.conaffinity = 1
    if floor_style == "checker":
        floor.rgba = [0.93, 0.97, 1.0, 1.0]
        add_checker_visual_tiles(spec, floor_size)
    else:
        floor.rgba = [float(value) for value in floor_rgba]
    floor.friction = [
        float(cfg.terrain.static_friction if floor_friction is None else floor_friction),
        0.005,
        0.0001,
    ]


def disable_robot_self_collisions(spec):
    for geom in iter_body_geoms(spec.worldbody):
        if geom.name == "floor" or geom.name.startswith("floor_checker_"):
            continue
        if geom.contype == 0 and geom.conaffinity == 0:
            continue
        geom.contype = 1
        geom.conaffinity = 2


def apply_contact_params(model, cfg, floor_friction, contact_margin):
    friction = float(cfg.terrain.static_friction if floor_friction is None else floor_friction)
    for geom_id in range(model.ngeom):
        geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
        if geom_name.startswith("floor_checker_"):
            continue
        model.geom_friction[geom_id] = [friction, 0.005, 0.0001]
        model.geom_margin[geom_id] = float(contact_margin)
        model.geom_gap[geom_id] = 0.0
        model.geom_solref[geom_id] = [0.02, 1.0]
        model.geom_solimp[geom_id] = [0.9, 0.95, 0.001, 0.5, 2.0]
        model.geom_condim[geom_id] = 3
        model.geom_priority[geom_id] = 1


def build_model(
    model_path,
    cfg,
    add_freejoint,
    add_floor,
    floor_size,
    floor_friction,
    floor_rgba,
    floor_style,
    disable_self_collisions,
    contact_margin,
    physics_dt,
    integrator,
):
    spec = mujoco.MjSpec()
    spec.from_file(str(model_path))

    if add_freejoint:
        root_body = spec.worldbody.first_body()
        if root_body is None:
            raise RuntimeError("MuJoCo URDF import produced no robot body.")
        freejoint = root_body.add_freejoint()
        freejoint.name = "floating_base"

    if add_floor:
        add_floor_if_missing(spec, cfg, floor_size, floor_friction, floor_rgba, floor_style)
    if disable_self_collisions:
        disable_robot_self_collisions(spec)

    model = spec.compile()
    model.opt.timestep = float(cfg.sim.dt if physics_dt is None else physics_dt)
    model.opt.gravity[:] = np.asarray(cfg.sim.gravity, dtype=np.float64)
    integrators = {
        "euler": mujoco.mjtIntegrator.mjINT_EULER,
        "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
        "implicit": mujoco.mjtIntegrator.mjINT_IMPLICIT,
        "rk4": mujoco.mjtIntegrator.mjINT_RK4,
    }
    model.opt.integrator = integrators[integrator]
    apply_contact_params(model, cfg, floor_friction, contact_margin)
    return model


def parse_file_effort_limits(model_path):
    root = ET.parse(model_path).getroot()
    efforts = {}

    if root.tag == "robot":
        for joint in root.findall("joint"):
            name = joint.attrib.get("name")
            limit = joint.find("limit")
            if name and limit is not None and "effort" in limit.attrib:
                efforts[name] = float(limit.attrib["effort"])
        return efforts

    if root.tag == "mujoco":
        for actuator in root.findall("./actuator/*"):
            joint_name = actuator.attrib.get("joint")
            forcerange = actuator.attrib.get("forcerange")
            if not joint_name or not forcerange:
                continue
            lo, hi = [float(value) for value in forcerange.split()]
            efforts[joint_name] = max(abs(lo), abs(hi))
    return efforts


def parse_model_actuator_effort_limits(model):
    efforts = {}
    for actuator_id in range(model.nu):
        if model.actuator_trntype[actuator_id] != mujoco.mjtTrn.mjTRN_JOINT:
            continue
        joint_id = int(model.actuator_trnid[actuator_id, 0])
        joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        if not joint_name:
            continue
        lo, hi = model.actuator_forcerange[actuator_id]
        if np.isfinite(lo) and np.isfinite(hi) and lo != hi:
            efforts[joint_name] = max(abs(float(lo)), abs(float(hi)))
    return efforts


def disable_mjcf_actuators(model):
    model.actuator_gainprm[:] = 0.0
    model.actuator_biasprm[:] = 0.0


def zero_controlled_passive_dynamics(model, joint_dof_addr):
    model.dof_armature[joint_dof_addr] = 0.0
    model.dof_damping[joint_dof_addr] = 0.0
    model.dof_frictionloss[joint_dof_addr] = 0.0


def movable_joint_names(model):
    joint_names = []
    for joint_id in range(model.njnt):
        if model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_FREE:
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        if name:
            joint_names.append(name)
    return joint_names


def freejoint_qpos_addr(model):
    for joint_id in range(model.njnt):
        if model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_FREE:
            return int(model.jnt_qposadr[joint_id])
    raise RuntimeError("MuJoCo model has no floating base joint.")


def resolve_base_body_id(model, preferred_name=None):
    candidates = [preferred_name] if preferred_name else ["base", "base_link", "trunk"]
    for name in candidates:
        if not name:
            continue
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body_id >= 0:
            return body_id, name
    named_bodies = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
        for body_id in range(model.nbody)
    ]
    raise KeyError(f"No floating base body found. Tried {candidates}; available bodies: {named_bodies}")


def quat_wxyz_to_euler_xyz(q):
    w, x, y, z = q
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch_arg = 2.0 * (w * y - z * x)
    pitch = np.arcsin(np.clip(pitch_arg, -1.0, 1.0))
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.array([roll, pitch, yaw], dtype=np.float32)


def make_commands(args, cfg):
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


def update_ee_command(commands, args, elapsed_s):
    start = np.array([args.ee_radius, args.ee_pitch, args.ee_yaw], dtype=np.float32)
    target = np.array([args.ee_target_radius, args.ee_target_pitch, args.ee_target_yaw], dtype=np.float32)
    if args.ee_traj_time <= 0.0:
        commands[3:6] = target
        return
    blend = np.clip(elapsed_s / args.ee_traj_time, 0.0, 1.0)
    commands[3:6] = (1.0 - blend) * start + blend * target


def command_scale(cfg):
    obs_scales = cfg.normalization.obs_scales
    return np.array(
        [
            obs_scales.lin_vel,
            obs_scales.lin_vel,
            obs_scales.ang_vel,
            obs_scales.ee_sphe_radius_cmd,
            obs_scales.ee_sphe_pitch_cmd,
            obs_scales.ee_sphe_yaw_cmd,
            obs_scales.end_effector_roll_cmd,
            obs_scales.end_effector_pitch_cmd,
            obs_scales.end_effector_yaw_cmd,
            obs_scales.ee_force,
            obs_scales.ee_force,
            obs_scales.ee_force,
            obs_scales.base_force,
            obs_scales.base_force,
            obs_scales.base_force,
        ],
        dtype=np.float32,
    )


def make_pd_gains(joint_names, cfg):
    p_gains = np.zeros(len(joint_names), dtype=np.float32)
    d_gains = np.zeros(len(joint_names), dtype=np.float32)
    for i, name in enumerate(joint_names):
        for key, value in cfg.control.stiffness.items():
            if key in name:
                p_gains[i] = value
                d_gains[i] = cfg.control.damping[key]
                break
    return p_gains, d_gains


def make_default_dof_pos(joint_names, cfg):
    missing = [name for name in joint_names if name not in cfg.init_state.default_joint_angles]
    if missing:
        raise KeyError(f"Missing default angles for joints: {missing}")
    return np.array([cfg.init_state.default_joint_angles[name] for name in joint_names], dtype=np.float32)


def make_policy(cfg, train_cfg, checkpoint, device, verbose=False):
    policy_cfg = {
        "actor_hidden_dims": train_cfg.policy.actor_hidden_dims,
        "critic_hidden_dims": train_cfg.policy.critic_hidden_dims,
        "activation": getattr(train_cfg.policy, "activation", "elu"),
        "init_noise_std": getattr(train_cfg.policy, "init_noise_std", 1.0),
    }
    redirect = contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())
    with redirect:
        actor_critic = ActorCritic(
            cfg.env.num_observations,
            cfg.env.num_privileged_obs,
            cfg.env.num_pred_obs,
            cfg.env.num_single_obs,
            cfg.env.num_actions,
            **policy_cfg,
        ).to(device)
    loaded = torch.load(checkpoint, map_location=device)
    actor_critic.load_state_dict(loaded["model_state_dict"])
    actor_critic.eval()
    return actor_critic


def get_base_velocity_local(model, data, base_body_id):
    velocity = np.zeros(6, dtype=np.float64)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, base_body_id, velocity, 1)
    return velocity[3:6].astype(np.float32), velocity[:3].astype(np.float32)


def build_single_obs(
    model,
    data,
    cfg,
    joint_qpos_addr,
    joint_dof_addr,
    base_body_id,
    default_dof_pos,
    last_actions,
    gait_phase,
    commands,
    commands_scale,
):
    obs_scales = cfg.normalization.obs_scales
    base_quat = data.xquat[base_body_id].copy()
    base_rpy = quat_wxyz_to_euler_xyz(base_quat)
    _, base_ang_vel = get_base_velocity_local(model, data, base_body_id)
    dof_pos = data.qpos[joint_qpos_addr].astype(np.float32)
    dof_vel = data.qvel[joint_dof_addr].astype(np.float32)
    sin_pos = np.sin(2.0 * np.pi * gait_phase)
    cos_pos = np.cos(2.0 * np.pi * gait_phase)

    obs = np.concatenate(
        [
            base_rpy[:2],
            base_ang_vel * obs_scales.ang_vel,
            (dof_pos[:CONTROLLED_ACTION_DOF] - default_dof_pos[:CONTROLLED_ACTION_DOF]) * obs_scales.dof_pos,
            dof_vel[:CONTROLLED_ACTION_DOF] * obs_scales.dof_vel,
            last_actions.astype(np.float32),
            np.array([sin_pos, cos_pos], dtype=np.float32),
            commands * commands_scale,
        ]
    ).astype(np.float32)
    if obs.shape[0] != cfg.env.num_single_obs:
        raise RuntimeError(f"Expected {cfg.env.num_single_obs} obs dims, got {obs.shape[0]}")
    return np.clip(obs, -cfg.normalization.clip_observations, cfg.normalization.clip_observations)


def walking_command(commands, cfg):
    return (
        abs(commands[0]) > cfg.commands.lin_vel_x_clip
        or abs(commands[1]) > cfg.commands.lin_vel_y_clip
        or abs(commands[2]) > cfg.commands.ang_vel_yaw_clip
    )


def apply_pd_torques(
    model,
    data,
    joint_qpos_addr,
    joint_dof_addr,
    p_gains,
    d_gains,
    default_dof_pos,
    torque_limits,
    actions,
    cfg,
):
    dof_pos = data.qpos[joint_qpos_addr].astype(np.float32)
    dof_vel = data.qvel[joint_dof_addr].astype(np.float32)
    target = default_dof_pos.copy()
    target[:CONTROLLED_ACTION_DOF] += actions * cfg.control.action_scale

    torques = p_gains * (target - dof_pos) - d_gains * dof_vel
    torques = np.clip(torques, -torque_limits, torque_limits)

    data.qfrc_applied[:] = 0.0
    for torque, dof_addr in zip(torques, joint_dof_addr):
        data.qfrc_applied[dof_addr] = torque
    return torques


def foot_geom_ids(model):
    named_ids = []
    for name in ("FL", "FR", "RL", "RR"):
        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if geom_id >= 0 and model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_SPHERE:
            named_ids.append(geom_id)
    if len(named_ids) == 4:
        return named_ids

    ids = []
    for geom_id in range(model.ngeom):
        if model.geom_type[geom_id] != mujoco.mjtGeom.mjGEOM_SPHERE:
            continue
        body_id = int(model.geom_bodyid[geom_id])
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
        geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
        label = f"{body_name} {geom_name}".lower()
        is_calf_foot_sphere = body_name in {"FL_calf", "FR_calf", "RL_calf", "RR_calf"} and model.geom_pos[geom_id, 2] < -0.18
        if "foot" in label or body_name in {"FL_foot", "FR_foot", "RL_foot", "RR_foot"} or is_calf_foot_sphere:
            ids.append(geom_id)
    if len(ids) < 4:
        raise RuntimeError(f"Could not identify four foot sphere geoms. Found ids={ids}")
    return ids[:4]


def foot_state(model, data):
    states = []
    for geom_id in foot_geom_ids(model):
        body_id = int(model.geom_bodyid[geom_id])
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or f"body{body_id}"
        geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or f"geom{geom_id}"
        radius = float(model.geom_size[geom_id, 0])
        center = data.geom_xpos[geom_id].copy()
        states.append(
            {
                "geom_id": geom_id,
                "name": f"{body_name}/{geom_name}",
                "center": center,
                "bottom": float(center[2] - radius),
            }
        )
    return states


def model_com(model, data):
    mass = model.body_mass.reshape(-1, 1)
    total_mass = float(model.body_mass.sum())
    return (data.xipos * mass).sum(axis=0) / total_mass


def support_margin_xy(feet, com):
    foot_xy = np.array([item["center"][:2] for item in feet], dtype=np.float64)
    mins = foot_xy.min(axis=0)
    maxs = foot_xy.max(axis=0)
    margins = np.array([com[0] - mins[0], maxs[0] - com[0], com[1] - mins[1], maxs[1] - com[1]])
    return float(margins.min()), mins, maxs


def state_diagnostics(model, data):
    feet = foot_state(model, data)
    com = model_com(model, data)
    margin, mins, maxs = support_margin_xy(feet, com)
    return {
        "feet": feet,
        "foot_bottoms": np.array([item["bottom"] for item in feet], dtype=np.float64),
        "com": com,
        "support_margin": margin,
        "support_min": mins,
        "support_max": maxs,
    }


def format_reset_diagnostics(info):
    foot_parts = [
        f"{item['name']}={item['bottom']:+.4f}"
        for item in info["feet"]
    ]
    com = info["com"]
    return (
        f"reset_base_z={info['base_z']:.4f}, foot_bottoms=[{', '.join(foot_parts)}], "
        f"com=({com[0]:+.4f},{com[1]:+.4f},{com[2]:+.4f}), "
        f"support_margin_xy={info['support_margin']:+.4f}"
    )


def format_step_state(model, data):
    info = state_diagnostics(model, data)
    bottoms = info["foot_bottoms"]
    com = info["com"]
    return (
        f"foot_bottom_min={bottoms.min():+.4f} foot_bottoms={np.round(bottoms, 4).tolist()} "
        f"com_xy=({com[0]:+.3f},{com[1]:+.3f}) support_margin_xy={info['support_margin']:+.4f}"
    )


def reset_state(model, data, joint_qpos_addr, default_dof_pos, free_qpos_addr, args):
    data.qpos[:] = 0.0
    data.qvel[:] = 0.0
    data.qpos[free_qpos_addr : free_qpos_addr + 3] = np.array([0.0, 0.0, args.base_height], dtype=np.float64)
    data.qpos[free_qpos_addr + 3 : free_qpos_addr + 7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    data.qpos[joint_qpos_addr] = default_dof_pos
    mujoco.mj_forward(model, data)
    if args.reset_height == "auto":
        bottoms = state_diagnostics(model, data)["foot_bottoms"]
        data.qpos[free_qpos_addr + 2] += -float(bottoms.min())
        mujoco.mj_forward(model, data)
    info = state_diagnostics(model, data)
    info["base_z"] = float(data.qpos[free_qpos_addr + 2])
    return info


def contact_summary(model, data, max_pairs=12):
    pairs = []
    for contact_id in range(min(data.ncon, max_pairs)):
        contact = data.contact[contact_id]
        g1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom1)) or str(int(contact.geom1))
        g2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom2)) or str(int(contact.geom2))
        pairs.append(f"{g1}:{g2}:{contact.dist:+.4f}")
    return "[" + ", ".join(pairs) + "]"


def run_sim(args):
    cfg = Go2ArmPosForceRoughCfg()
    train_cfg = Go2ArmPosForceRoughCfgPPO()
    add_flat_floor = args.terrain == "flat" and not args.no_floor
    if args.unilab_mjcf:
        args.model = UNILAB_MJCF_MODEL

    checkpoint = args.checkpoint if args.checkpoint else latest_checkpoint(args.load_run, args.checkpoint_iter)
    checkpoint = checkpoint.resolve()

    with tempfile.TemporaryDirectory(prefix="go2arm_mujoco_") as tmpdir:
        if model_is_urdf(args.model):
            sanitized_path = args.keep_sanitized_urdf or Path(tmpdir) / "go2arm_sanitized.urdf"
            patched_links = sanitize_urdf_for_mujoco(args.model, sanitized_path)
            model_path = sanitized_path
        else:
            patched_links = []
            model_path = args.model
        model = build_model(
            model_path,
            cfg,
            add_freejoint=model_is_urdf(args.model),
            add_floor=add_flat_floor,
            floor_size=args.floor_size,
            floor_friction=args.floor_friction,
            floor_rgba=args.floor_rgba,
            floor_style=args.floor_style,
            disable_self_collisions=not args.enable_self_collisions,
            contact_margin=args.contact_margin,
            physics_dt=args.physics_dt,
            integrator=args.integrator,
        )

        joint_names = movable_joint_names(model)
        joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names]
        joint_qpos_addr = np.array([model.jnt_qposadr[jid] for jid in joint_ids], dtype=np.int32)
        joint_dof_addr = np.array([model.jnt_dofadr[jid] for jid in joint_ids], dtype=np.int32)
        free_qpos_addr = freejoint_qpos_addr(model)

        if joint_names[:CONTROLLED_ACTION_DOF] != EXPECTED_CONTROLLED_JOINT_ORDER:
            print(
                "Warning: MuJoCo controlled joint order differs from UniFP go2arm training order; "
                "policy actions may be mapped incorrectly."
            )

        default_dof_pos = make_default_dof_pos(joint_names, cfg)
        p_gains, d_gains = make_pd_gains(joint_names, cfg)
        p_gains *= float(args.kp_scale)
        d_gains *= float(args.kd_scale)
        model_efforts = parse_file_effort_limits(args.model)
        model_efforts.update(parse_model_actuator_effort_limits(model))
        if args.torque_limits_from == "training" and DEFAULT_URDF_MODEL.exists():
            efforts = model_efforts
            efforts.update(parse_file_effort_limits(DEFAULT_URDF_MODEL))
        else:
            efforts = model_efforts
        torque_limits = np.array([efforts.get(name, np.inf) for name in joint_names], dtype=np.float32)

        if not args.keep_mjcf_actuators:
            disable_mjcf_actuators(model)
        if args.zero_passive_dynamics:
            zero_controlled_passive_dynamics(model, joint_dof_addr)

        data = mujoco.MjData(model)
        reset_info = reset_state(model, data, joint_qpos_addr, default_dof_pos, free_qpos_addr, args)

        base_body_id, base_body_name = resolve_base_body_id(model, args.base_body)
        commands = make_commands(args, cfg)
        commands_scale = command_scale(cfg)
        last_actions = np.zeros(cfg.env.num_actions, dtype=np.float32)
        filtered_actions = np.zeros(cfg.env.num_actions, dtype=np.float32)
        obs_history = deque(
            [np.zeros(cfg.env.num_single_obs, dtype=np.float32) for _ in range(cfg.env.frame_stack)],
            maxlen=cfg.env.frame_stack,
        )
        gait_phase = 0.0
        control_dt = cfg.sim.dt * cfg.control.decimation
        physics_dt = float(model.opt.timestep)
        sim_substeps = max(1, int(round(control_dt / physics_dt)))
        effective_control_dt = sim_substeps * physics_dt
        if abs(effective_control_dt - control_dt) > 1e-9:
            print(
                f"Warning: control_dt={control_dt:.6f} is not an integer multiple of physics_dt={physics_dt:.6f}; "
                f"using effective_control_dt={effective_control_dt:.6f}."
            )
            control_dt = effective_control_dt
        policy = None if args.zero_actions else make_policy(
            cfg,
            train_cfg,
            checkpoint,
            torch.device(args.device),
            verbose=args.verbose_policy,
        )

        def append_current_obs(step_idx):
            nonlocal gait_phase
            update_ee_command(commands, args, step_idx * control_dt)
            single_obs = build_single_obs(
                model,
                data,
                cfg,
                joint_qpos_addr,
                joint_dof_addr,
                base_body_id,
                default_dof_pos,
                last_actions,
                gait_phase,
                commands,
                commands_scale,
            )
            obs_history.append(single_obs)
            return single_obs

        def step_physics_with_actions(actions_np):
            nonlocal last_actions, gait_phase
            torques = None
            for _ in range(sim_substeps):
                torques = apply_pd_torques(
                    model,
                    data,
                    joint_qpos_addr,
                    joint_dof_addr,
                    p_gains,
                    d_gains,
                    default_dof_pos,
                    torque_limits,
                    actions_np,
                    cfg,
                )
                mujoco.mj_step(model, data)

            last_actions = actions_np
            if walking_command(commands, cfg):
                gait_phase = (gait_phase + control_dt / cfg.rewards.cycle_time) % 1.0
            else:
                gait_phase = 0.0
            return torques

        def step_policy(step_idx, append_obs=True):
            nonlocal gait_phase, last_actions, filtered_actions
            if append_obs:
                append_current_obs(step_idx)
            obs = np.stack(list(obs_history), axis=0).reshape(1, -1)
            obs_tensor = torch.from_numpy(obs).to(args.device)
            if args.zero_actions:
                actions_np = np.zeros(cfg.env.num_actions, dtype=np.float32)
            else:
                with torch.no_grad():
                    latent = policy.adaptation_encoder_module(obs_tensor)
                    obs_now = obs_tensor[:, -cfg.env.num_single_obs :]
                    actions = policy.actor_body(torch.cat((obs_now, latent), dim=-1))
                actions_np = actions.cpu().numpy().reshape(-1).astype(np.float32)
            actions_np = np.clip(actions_np, -cfg.normalization.clip_actions, cfg.normalization.clip_actions)
            if args.action_clip is not None:
                actions_np = np.clip(actions_np, -args.action_clip, args.action_clip)
            alpha = float(np.clip(args.action_filter, 0.0, 1.0))
            filtered_actions = alpha * actions_np + (1.0 - alpha) * filtered_actions
            actions_np = filtered_actions.astype(np.float32)
            return step_physics_with_actions(actions_np)

        print(f"checkpoint: {checkpoint}")
        print(f"model: {args.model}")
        print(f"sanitized inertial links: {patched_links}")
        print(f"base_body: {base_body_name}")
        print(
            f"terrain={'flat_plane' if add_flat_floor else 'none'}, "
            f"floor={'enabled' if add_flat_floor else 'disabled'}, "
            f"floor_style={args.floor_style}, "
            f"floor_size={args.floor_size}, "
            f"floor_friction={cfg.terrain.static_friction if args.floor_friction is None else args.floor_friction}, "
            f"contact_margin={args.contact_margin}, "
            f"physics_dt={physics_dt}, substeps_per_policy_step={sim_substeps}, integrator={args.integrator}"
        )
        print(f"joints: {joint_names}")
        print(f"torque_limits: {torque_limits.tolist()}")
        print(
            f"mjcf_actuators={'kept' if args.keep_mjcf_actuators else 'disabled'}, "
            f"passive_dynamics={'zeroed' if args.zero_passive_dynamics else 'kept'}, "
            f"torque_limits_from={args.torque_limits_from}, "
            f"self_collisions={'enabled' if args.enable_self_collisions else 'disabled'}, "
            f"kp_scale={args.kp_scale}, kd_scale={args.kd_scale}, "
            f"action_clip={args.action_clip}, action_filter={args.action_filter}"
        )
        print(f"reset_height={args.reset_height}: {format_reset_diagnostics(reset_info)}")
        print(
            f"command: lin=({commands[0]:.3f}, {commands[1]:.3f}), yaw={commands[2]:.3f}, "
            f"ee_start=({args.ee_radius:.3f}, {args.ee_pitch:.3f}, {args.ee_yaw:.3f}), "
            f"ee_target=({args.ee_target_radius:.3f}, {args.ee_target_pitch:.3f}, {args.ee_target_yaw:.3f}), "
            f"ee_traj_time={args.ee_traj_time:.3f}, "
            f"ee_orn_cmd=({commands[6]:.3f}, {commands[7]:.3f}, {commands[8]:.3f}), "
            f"ee_force_cmd=({commands[9]:.3f}, {commands[10]:.3f}, {commands[11]:.3f}), "
            f"base_force_cmd=({commands[12]:.3f}, {commands[13]:.3f}, {commands[14]:.3f})"
        )
        print(f"warmup_zero_steps: {args.warmup_zero_steps}")

        min_base_z = float("inf")
        max_abs_roll = 0.0
        max_abs_pitch = 0.0
        max_abs_action = 0.0
        max_abs_torque = 0.0
        ever_fallen = False

        viewer_ctx = None
        if args.viewer:
            mujoco_viewer = importlib.import_module("mujoco.viewer")
            viewer_ctx = mujoco_viewer.launch_passive(model, data)

        try:
            for warmup_step in range(max(0, args.warmup_zero_steps)):
                append_current_obs(warmup_step)
                step_physics_with_actions(np.zeros(cfg.env.num_actions, dtype=np.float32))

            if args.history_init == "repeat":
                first_obs = append_current_obs(max(0, args.warmup_zero_steps))
                obs_history.clear()
                for _ in range(cfg.env.frame_stack):
                    obs_history.append(first_obs.copy())

            for step in range(args.steps):
                start = time.time()
                torques = step_policy(step)
                base_rpy = quat_wxyz_to_euler_xyz(data.xquat[base_body_id])
                base_z = float(data.xpos[base_body_id, 2])
                min_base_z = min(min_base_z, base_z)
                max_abs_roll = max(max_abs_roll, abs(float(base_rpy[0])))
                max_abs_pitch = max(max_abs_pitch, abs(float(base_rpy[1])))
                max_abs_action = max(max_abs_action, float(np.max(np.abs(last_actions))))
                max_abs_torque = max(max_abs_torque, float(np.max(np.abs(torques))))

                fallen_now = base_z < 0.18 or abs(base_rpy[0]) > 1.0 or abs(base_rpy[1]) > 1.0
                first_fall = fallen_now and not ever_fallen
                ever_fallen = ever_fallen or fallen_now
                if args.print_every > 0 and (step % args.print_every == 0 or first_fall):
                    base_lin_vel, base_ang_vel = get_base_velocity_local(model, data, base_body_id)
                    print(
                        f"step={step:05d} z={base_z:.3f} roll={base_rpy[0]:+.3f} pitch={base_rpy[1]:+.3f} "
                        f"yaw={base_rpy[2]:+.3f} v=({base_lin_vel[0]:+.3f},{base_lin_vel[1]:+.3f}) "
                        f"wz={base_ang_vel[2]:+.3f} action_max={np.max(np.abs(last_actions)):.3f}"
                    )
                    if args.debug_contacts:
                        print(f"  contacts n={data.ncon} {contact_summary(model, data)}")
                    if args.debug_state:
                        print(f"  state {format_step_state(model, data)}")
                    if args.debug_torques:
                        torque_parts = [f"{name}={torque:+.2f}" for name, torque in zip(joint_names, torques)]
                        print("  torques " + " ".join(torque_parts))

                if viewer_ctx is not None:
                    viewer_ctx.sync()
                    if not viewer_ctx.is_running():
                        break

                if fallen_now and args.fail_on_fall:
                    break
                if args.realtime:
                    elapsed = time.time() - start
                    time.sleep(max(0.0, control_dt - elapsed))
        finally:
            if viewer_ctx is not None:
                viewer_ctx.close()

        base_pos = data.xpos[base_body_id].copy()
        print(
            "summary: "
            f"steps={step + 1}, fallen={ever_fallen}, base_pos=({base_pos[0]:.3f},{base_pos[1]:.3f},{base_pos[2]:.3f}), "
            f"min_z={min_base_z:.3f}, max_abs_roll={max_abs_roll:.3f}, max_abs_pitch={max_abs_pitch:.3f}, "
            f"max_abs_action={max_abs_action:.3f}, max_abs_torque={max_abs_torque:.3f}"
        )

        if ever_fallen and args.fail_on_fall:
            raise SystemExit(2)


if __name__ == "__main__":
    run_sim(parse_args())
