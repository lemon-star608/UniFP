from legged_gym import LEGGED_GYM_ROOT_DIR, LEGGED_GYM_ENVS_DIR


from legged_gym.envs.b2.b2z1_pos_force_config import B2Z1PosForceRoughCfg, B2Z1PosForceRoughCfgPPO
from legged_gym.envs.go2arm.go2arm_pos_force_config import Go2ArmPosForceRoughCfg, Go2ArmPosForceRoughCfgPPO
from legged_gym.envs.aliengoarm.aliengoarm_pos_force_config import AliengoArmPosForceRoughCfg, AliengoArmPosForceRoughCfgPPO

from .base.legged_robot import LeggedRobot
from .b2.legged_robot_b2z1_pos_force import LeggedRobot_b2z1_pos_force
from .go2arm.legged_robot_go2arm_pos_force import LeggedRobot_go2arm_pos_force
from .aliengoarm.legged_robot_aliengoarm_pos_force import LeggedRobot_aliengoarm_pos_force

from legged_gym.utils.task_registry import task_registry


task_registry.register( "b2z1_pos_force", LeggedRobot_b2z1_pos_force, B2Z1PosForceRoughCfg(), B2Z1PosForceRoughCfgPPO())
task_registry.register( "go2arm_pos_force", LeggedRobot_go2arm_pos_force, Go2ArmPosForceRoughCfg(), Go2ArmPosForceRoughCfgPPO())
task_registry.register( "aliengoarm_pos_force", LeggedRobot_aliengoarm_pos_force, AliengoArmPosForceRoughCfg(), AliengoArmPosForceRoughCfgPPO())
