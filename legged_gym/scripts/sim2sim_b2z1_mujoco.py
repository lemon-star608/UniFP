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


def load_b2z1_cfg_classes():
    # Avoid importing legged_gym.envs.__init__, which initializes Isaac Gym.
    envs_pkg = types.ModuleType("legged_gym.envs")
    envs_pkg.__path__ = [str(ROOT / "legged_gym/envs")]
    base_pkg = types.ModuleType("legged_gym.envs.base")
    base_pkg.__path__ = [str(ROOT / "legged_gym/envs/base")]
    b2_pkg = types.ModuleType("legged_gym.envs.b2")
    b2_pkg.__path__ = [str(ROOT / "legged_gym/envs/b2")]
    sys.modules.setdefault("legged_gym.envs", envs_pkg)
    sys.modules.setdefault("legged_gym.envs.base", base_pkg)
    sys.modules.setdefault("legged_gym.envs.b2", b2_pkg)

    load_module("legged_gym.envs.base.base_config", ROOT / "legged_gym/envs/base/base_config.py")
    load_module(
        "legged_gym.envs.base.legged_robot_config",
        ROOT / "legged_gym/envs/base/legged_robot_config.py",
    )
    cfg_module = load_module(
        "legged_gym.envs.b2.b2z1_pos_force_config",
        ROOT / "legged_gym/envs/b2/b2z1_pos_force_config.py",
    )
    return cfg_module.B2Z1PosForceRoughCfg, cfg_module.B2Z1PosForceRoughCfgPPO


B2Z1PosForceRoughCfg, B2Z1PosForceRoughCfgPPO = load_b2z1_cfg_classes()


CONTROLLED_ACTION_DOF = 17
DEFAULT_MJCF_MODEL = ROOT / "resources/robots/b2z1/mujoco/b2z1_mujoco.xml"
DEFAULT_URDF_MODEL = ROOT / "resources/robots/b2z1/b2z1.urdf"


def parse_args():
    parser = argparse.ArgumentParser(description="Run b2z1_pos_force policy in MuJoCo.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MJCF_MODEL)
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to model_*.pt. Defaults to latest b2z1 checkpoint.")
    parser.add_argument("--load-run", type=str, default=None, help="Run directory name under logs/b2z1_pos_force.")
    parser.add_argument("--checkpoint-iter", type=int, default=-1, help="Checkpoint iteration inside --load-run. -1 means latest.")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--lin-vel-x", type=float, default=0.25)
    parser.add_argument("--lin-vel-y", type=float, default=0.0)
    parser.add_argument("--ang-vel-yaw", type=float, default=0.0)
    parser.add_argument("--ee-radius", type=float, default=B2Z1PosForceRoughCfg.goal_ee.ranges.init_pos_start[0])
    parser.add_argument("--ee-pitch", type=float, default=B2Z1PosForceRoughCfg.goal_ee.ranges.init_pos_start[1])
    parser.add_argument("--ee-yaw", type=float, default=B2Z1PosForceRoughCfg.goal_ee.ranges.init_pos_start[2])
    parser.add_argument("--ee-target-radius", type=float, default=B2Z1PosForceRoughCfg.goal_ee.ranges.init_pos_end[0])
    parser.add_argument("--ee-target-pitch", type=float, default=B2Z1PosForceRoughCfg.goal_ee.ranges.init_pos_end[1])
    parser.add_argument("--ee-target-yaw", type=float, default=B2Z1PosForceRoughCfg.goal_ee.ranges.init_pos_end[2])
    parser.add_argument("--ee-traj-time", type=float, default=2.0, help="Seconds to interpolate EE spherical command from start to target.")
    parser.add_argument("--base-height", type=float, default=B2Z1PosForceRoughCfg.init_state.pos[2])
    parser.add_argument("--print-every", type=int, default=100)
    parser.add_argument("--viewer", action="store_true", help="Open an interactive MuJoCo viewer.")
    parser.add_argument("--realtime", action="store_true", help="Sleep to match policy/control time.")
    parser.add_argument("--keep-sanitized-urdf", type=Path, default=None, help="Write the sanitized URDF to this path.")
    parser.add_argument("--fail-on-fall", action="store_true")
    parser.add_argument("--zero-actions", action="store_true", help="Bypass policy and hold default action targets.")
    parser.add_argument("--verbose-policy", action="store_true", help="Print actor-critic network architecture at startup.")
    return parser.parse_args()


def latest_checkpoint(load_run=None, checkpoint_iter=-1):
    log_root = ROOT / "logs/b2z1_pos_force"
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
            return True
        geom = geom.next_geom()
    return False


def add_floor_if_missing(spec, cfg):
    if worldbody_has_geom(spec, "floor"):
        return
    floor = spec.worldbody.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [0.0, 0.0, 0.05]
    floor.rgba = [0.35, 0.38, 0.42, 1.0]
    floor.friction = [
        float(cfg.terrain.static_friction),
        0.005,
        0.0001,
    ]


def build_model(model_path, cfg, add_freejoint):
    spec = mujoco.MjSpec()
    spec.from_file(str(model_path))

    if add_freejoint:
        root_body = spec.worldbody.first_body()
        if root_body is None:
            raise RuntimeError("MuJoCo URDF import produced no robot body.")
        freejoint = root_body.add_freejoint()
        freejoint.name = "floating_base"

    add_floor_if_missing(spec, cfg)

    model = spec.compile()
    model.opt.timestep = float(cfg.sim.dt)
    model.opt.gravity[:] = np.asarray(cfg.sim.gravity, dtype=np.float64)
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
        for motor in root.findall("./actuator/motor"):
            joint_name = motor.attrib.get("joint")
            ctrlrange = motor.attrib.get("ctrlrange")
            if not joint_name or not ctrlrange:
                continue
            lo, hi = [float(value) for value in ctrlrange.split()]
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
        lo, hi = model.actuator_ctrlrange[actuator_id]
        if np.isfinite(lo) and np.isfinite(hi) and lo != hi:
            efforts[joint_name] = max(abs(float(lo)), abs(float(hi)))
    return efforts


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


def reset_state(model, data, joint_qpos_addr, default_dof_pos, free_qpos_addr, args):
    data.qpos[:] = 0.0
    data.qvel[:] = 0.0
    data.qpos[free_qpos_addr : free_qpos_addr + 3] = np.array([0.0, 0.0, args.base_height], dtype=np.float64)
    data.qpos[free_qpos_addr + 3 : free_qpos_addr + 7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    data.qpos[joint_qpos_addr] = default_dof_pos
    mujoco.mj_forward(model, data)


def run_sim(args):
    cfg = B2Z1PosForceRoughCfg()
    train_cfg = B2Z1PosForceRoughCfgPPO()

    checkpoint = args.checkpoint if args.checkpoint else latest_checkpoint(args.load_run, args.checkpoint_iter)
    checkpoint = checkpoint.resolve()

    with tempfile.TemporaryDirectory(prefix="b2z1_mujoco_") as tmpdir:
        if model_is_urdf(args.model):
            sanitized_path = args.keep_sanitized_urdf or Path(tmpdir) / "b2z1_sanitized.urdf"
            patched_links = sanitize_urdf_for_mujoco(args.model, sanitized_path)
            model_path = sanitized_path
        else:
            patched_links = []
            model_path = args.model
        model = build_model(model_path, cfg, add_freejoint=model_is_urdf(args.model))

        joint_names = movable_joint_names(model)
        joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names]
        joint_qpos_addr = np.array([model.jnt_qposadr[jid] for jid in joint_ids], dtype=np.int32)
        joint_dof_addr = np.array([model.jnt_dofadr[jid] for jid in joint_ids], dtype=np.int32)
        free_qpos_addr = freejoint_qpos_addr(model)

        if joint_names[:CONTROLLED_ACTION_DOF] != list(cfg.init_state.default_joint_angles.keys())[:CONTROLLED_ACTION_DOF]:
            print("Warning: MuJoCo joint order differs from config insertion order; using MuJoCo joint names for mapping.")

        default_dof_pos = make_default_dof_pos(joint_names, cfg)
        p_gains, d_gains = make_pd_gains(joint_names, cfg)
        efforts = parse_file_effort_limits(args.model)
        efforts.update(parse_model_actuator_effort_limits(model))
        torque_limits = np.array([efforts.get(name, np.inf) for name in joint_names], dtype=np.float32)

        data = mujoco.MjData(model)
        reset_state(model, data, joint_qpos_addr, default_dof_pos, free_qpos_addr, args)

        base_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        commands = make_commands(args, cfg)
        commands_scale = command_scale(cfg)
        last_actions = np.zeros(cfg.env.num_actions, dtype=np.float32)
        obs_history = deque(
            [np.zeros(cfg.env.num_single_obs, dtype=np.float32) for _ in range(cfg.env.frame_stack)],
            maxlen=cfg.env.frame_stack,
        )
        gait_phase = 0.0
        control_dt = cfg.sim.dt * cfg.control.decimation
        policy = None if args.zero_actions else make_policy(
            cfg,
            train_cfg,
            checkpoint,
            torch.device(args.device),
            verbose=args.verbose_policy,
        )

        def step_policy(step_idx):
            nonlocal gait_phase, last_actions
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

            torques = None
            for _ in range(cfg.control.decimation):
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

        print(f"checkpoint: {checkpoint}")
        print(f"model: {args.model}")
        print(f"sanitized inertial links: {patched_links}")
        print(f"joints: {joint_names}")
        print(
            f"command: lin=({commands[0]:.3f}, {commands[1]:.3f}), yaw={commands[2]:.3f}, "
            f"ee_start=({args.ee_radius:.3f}, {args.ee_pitch:.3f}, {args.ee_yaw:.3f}), "
            f"ee_target=({args.ee_target_radius:.3f}, {args.ee_target_pitch:.3f}, {args.ee_target_yaw:.3f}), "
            f"ee_traj_time={args.ee_traj_time:.3f}"
        )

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
