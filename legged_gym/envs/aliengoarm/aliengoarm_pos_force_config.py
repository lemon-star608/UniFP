"""Config for AlienGo (quadruped) + AirBot-Play (6-DOF arm) unified
position-force whole-body control.

Inherits the (verified, trains-OK) go2arm config and overrides ONLY the
AlienGo-specific values. Same 18-DOF / fixed-gripper structure, so obs/action
dims and env logic carry over unchanged.

AlienGo vs go2:
  * Heavier trunk (~11.6 kg vs 6.9 kg) -> arm is a smaller fraction (~16% vs
    20%), so balance is actually easier than go2.
  * Real leg motor torque limits live in the URDF (hip/thigh 35.278, calf 44.4)
    and are read via effort -- no config override needed.
  * Arm mounts on the bigger trunk; see env arm_base_offset [0, 0, 0.056].
  * Leg default angles (0.1/0.8/-1.5) are within AlienGo limits, inherited.

NOTE: arm mount offset and standing height are GEOMETRIC ESTIMATES; re-measure
on the real robot before sim2real.
"""
from legged_gym.envs.go2arm.go2arm_pos_force_config import (
    Go2ArmPosForceRoughCfg, Go2ArmPosForceRoughCfgPPO)


class AliengoArmPosForceRoughCfg(Go2ArmPosForceRoughCfg):

    class init_state(Go2ArmPosForceRoughCfg.init_state):
        # AlienGo stands a bit taller than go2.
        pos = [0.0, 0.0, 0.45]
        # leg + arm default angles inherited from go2arm (all within AlienGo
        # joint limits: hip[-1.22,1.22], thigh[-1.57,3.49], calf[-2.78,-0.65]).
        default_joint_angles = dict(Go2ArmPosForceRoughCfg.init_state.default_joint_angles)

    class control(Go2ArmPosForceRoughCfg.control):
        # AlienGo is heavier; start from go2's Isaac-verified leg PD (300/500)
        # which is a reasonable basis for AlienGo too. Arm gains inherited
        # (same AirBot Play arm). Substring-matched against dof names.
        stiffness = {'hip': 300., 'thigh': 300., 'calf': 500.,
                     'joint1': 64., 'joint2': 128., 'joint3': 64.,
                     'joint4': 64., 'joint5': 64., 'joint6': 64.}  # [N*m/rad]
        damping = {'hip': 7.5, 'thigh': 7.5, 'calf': 12.5,
                   'joint1': 1.5, 'joint2': 3.0, 'joint3': 1.5,
                   'joint4': 1.5, 'joint5': 1.5, 'joint6': 1.5}     # [N*m*s/rad]
        action_scale = 0.25
        decimation = 4

    class asset(Go2ArmPosForceRoughCfg.asset):
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/aliengoarm/aliengoarm.urdf'
        name = "aliengoarm"
        # foot/thigh/gripper names + flip_visual + self_collisions inherited.

    class rewards(Go2ArmPosForceRoughCfg.rewards):
        base_height_target = 0.42   # AlienGo standing trunk height (taller than go2)


class AliengoArmPosForceRoughCfgPPO(Go2ArmPosForceRoughCfgPPO):
    class runner(Go2ArmPosForceRoughCfgPPO.runner):
        run_name = ''
        experiment_name = 'aliengoarm_pos_force'
