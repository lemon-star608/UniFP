"""Environment for AlienGo (quadruped) + AirBot-Play (6-DOF arm) unified
position-force whole-body control.

Subclasses the go2arm env, which already carries the full, verified 18-DOF /
fixed-gripper / force-control implementation (all the MJCF-conversion bug fixes
and the 18-DOF accounting). AlienGo shares the exact same DOF layout
(12 leg + 6 arm, fixed gripper), so the ONLY robot-specific override is the
arm-base mount offset used to anchor the EE-goal spherical reference frame.

AlienGo trunk collision box is 0.647 x 0.15 x 0.112, top face at z=0.056, so the
arm mounts at the trunk-top center: arm_base_offset = [0, 0, 0.056]. This is a
GEOMETRIC ESTIMATE matching build_aliengoarm_urdf's ARM_MOUNT_XYZ; re-measure on
the real robot before sim2real.
"""
import torch

from isaacgym.torch_utils import *
from legged_gym.envs.go2arm.legged_robot_go2arm_pos_force import LeggedRobot_go2arm_pos_force


class LeggedRobot_aliengoarm_pos_force(LeggedRobot_go2arm_pos_force):

    def _init_buffers(self):
        super()._init_buffers()
        # AlienGo arm mount (trunk-top center). Overrides go2's [0.0045,0,0.0945].
        # In-place [:] preserves the parent's (num_envs, 3) shape.
        self.arm_base_offset[:] = torch.tensor([0.0, 0.0, 0.056],
                                               device=self.device, dtype=torch.float)
