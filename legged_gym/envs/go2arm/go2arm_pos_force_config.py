"""Config for the go2 (quadruped) + AirBot-Play (6-DOF arm) unified
position-force whole-body control task.

Assets converted from UniLab's go2_arm MJCF (go2_with_arm_mjx_full_collision.xml)
to URDF (resources/robots/go2arm/go2arm.urdf). Mirrors the B2Z1 task but:
  * 18 actuated DOF = 12 legs + 6 arm joints (joint1..joint6); gripper FIXED
    (num_gripper_joints=0). Force/position control acts on `ee_gripper_link`.
  * Observation dims vs B2Z1 (17->18 actuated dof):
        num_single_obs:            73 -> 76   (+3: dof_pos/dof_vel/actions)
        single_num_privileged_obs: 149 -> 153 (+4: motor_strength + 2x dof + actions)
    mass_params stays 22 for policy compatibility: base mass, base COM,
    gripper mass, and the legacy 17-link leg/base randomization slots.
  * Gains/poses aligned to UniLab go2_arm; goal_ee re-scaled for AirBot reach.
"""
from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO
import numpy as np


class Go2ArmPosForceRoughCfg( LeggedRobotCfg ):

    class goal_ee:
        num_commands = 3
        traj_time = [1, 3]
        hold_time = [0.5, 2]
        collision_upper_limits = [0.25, 0.2, -0.15]
        collision_lower_limits = [-0.7, -0.2, -0.8]
        underground_limit = -0.7
        num_collision_check_samples = 10
        command_mode = 'sphere'
        arm_induced_pitch = 0.38

        class sphere_center:
            x_offset = 0.2   # relative to base
            y_offset = 0
            z_invariant_offset = 0.6   # relative to terrain (go2 lower than b2)

        class ranges:
            init_pos_start = [0.5, np.pi/4, 0]
            init_pos_end = [0.5, 0, 0]
            # AirBot Play reach ~0.6 m (shorter than Z1). Keep a conservative
            # spherical workspace so EE goals stay reachable.
            pos_l = [0.25, 0.60]
            pos_p = [-2 * np.pi / 5, 2 * np.pi / 5]
            pos_y = [-3 * np.pi / 5, 3 * np.pi / 5]

            delta_orn_r = [-0.5, 0.5]
            delta_orn_p = [-0.5, 0.5]
            delta_orn_y = [-0.5, 0.5]

        sphere_error_scale = [1, 1, 1]
        orn_error_scale = [1, 1, 1]

    class init_state( LeggedRobotCfg.init_state ):
        pos = [0.0, 0.0, 0.3235]   # spawn height: foot spheres start near contact on flat ground
        default_joint_angles = {  # = target angles [rad] when action = 0.0
            'FL_hip_joint': 0.1,
            'FL_thigh_joint': 0.8,
            'FL_calf_joint': -1.5,

            'RL_hip_joint': 0.1,
            'RL_thigh_joint': 0.8,
            'RL_calf_joint': -1.5,

            'FR_hip_joint': -0.1,
            'FR_thigh_joint': 0.8,
            'FR_calf_joint': -1.5,

            'RR_hip_joint': -0.1,
            'RR_thigh_joint': 0.8,
            'RR_calf_joint': -1.5,

            # AirBot Play 6-DOF arm -- FOLDED neutral pose (Isaac-Gym verified).
            # Keeps the arm CoM close to the trunk so the legs can hold it; an
            # extended pose (all-zero) pushes CoM far out and the robot topples.
            'joint1': 0.0,    # [-3.14, 2.09]
            'joint2': -1.0,   # [-2.96, 0.17]
            'joint3': 1.5,    # [-0.087, 3.14]
            'joint4': 0.0,    # [-2.96, 2.96]
            'joint5': 0.0,    # [-1.74, 1.74]
            'joint6': 0.0,    # [-3.14, 3.14]
        }
        rand_yaw_range = np.pi/2
        origin_perturb_range = 0.5
        init_vel_perturb_range = 0.1

    class domain_rand:
        observe_priv = True
        randomize_friction = True
        friction_range = [0.5, 1.8]
        randomize_base_mass = True
        added_mass_range = [0., 4.]
        randomize_base_com = True
        added_com_range_x = [-0.05, 0.05]
        added_com_range_y = [-0.05, 0.05]
        added_com_range_z = [-0.05, 0.05]
        randomize_leg_mass = False
        leg_mass_scale_range = [-0.20, 0.20]
        randomize_motor = True
        leg_motor_strength_range = [0.85, 1.15]
        arm_motor_strength_range = [0.85, 1.15]

        randomize_rigids_after_start = False
        randomize_restitution = False
        restitution_range = [0.0, 1.0]

        randomize_gripper_mass = True
        gripper_added_mass_range = [0, 0.12]

        # Root-velocity push DR. This starts immediately when enabled and is not
        # gated by commands.force_start_step; zero-command pushes are amplified
        # 2.5x inside _push_robots().
        push_robots = True
        push_interval_s = 8
        max_push_vel_xy = 0.3

    class env( LeggedRobotCfg.env ):
        num_gripper_joints = 0   # fixed gripper -> no gripper DOF
        num_actions = 18         # 12 leg + 6 arm
        num_torques = 18
        frame_stack = 32
        c_frame_stack = 3
        num_single_obs = 76          # 73 (b2z1) + 3 (dof_pos/dof_vel/actions: 17->18)
        num_pred_obs = 12
        num_observations = int(frame_stack * num_single_obs)
        single_num_privileged_obs = 153  # 149 (b2z1) + 4 (motor_strength + 2x dof + actions); mass_params stays 22
        num_privileged_obs = int(c_frame_stack * single_num_privileged_obs)

        observe_gait_commands = False
        frequencies = 1.0

        action_delay = 3
        teleop_mode = False

    class commands:
        curriculum = False
        max_curriculum = 1.
        num_commands = 15
        resampling_time = 5.
        heading_command = False
        class ranges:
            lin_vel_x = [-0.6, 0.6]
            lin_vel_y = [-0.4, 0.4]
            ang_vel_yaw = [-0.6, 0.6]
        ang_vel_yaw_clip = 0.2
        ang_vel_pitch_clip = 0.5
        lin_vel_x_clip = 0.1
        lin_vel_y_clip = 0.1

        zero_vel_cmd_prob = 0.3
        zero_vel_cmd_prob_after_force = 0.8

        # Push gripper (force applied at the ee_gripper_link frame)
        push_gripper_stators = True
        push_gripper_interval_s_cmd = [5.0, 10.0]
        push_gripper_duration_s_cmd = [0.5, 1.5]
        gripper_forced_prob_cmd = 0.4
        push_gripper_interval_s_ext = [6.0, 12.0]
        push_gripper_duration_s_ext = [0.5, 1.5]
        gripper_forced_prob_ext = 0.3
        randomize_gripper_force_gains = True
        gripper_force_kp_range = [200., 200.]
        gripper_force_kd_range = [3.0, 3.0]
        gripper_prop_kd = 0.1

        max_push_force_xyz_gripper_cmd = [-18, 18]
        max_push_force_xyz_gripper_ext = [-15, 15]

        settling_time_force_gripper_s = 0.5

        # Push base
        push_robot_base = True
        push_base_interval_s_cmd = [5.0, 10.0]
        push_base_duration_s_cmd = [0.5, 1.5]
        base_forced_prob_cmd = 0.4
        push_base_interval_s_ext = [8.0, 14.0]
        push_base_duration_s_ext = [0.5, 1.5]
        base_forced_prob_ext = 0.3
        randomize_base_force_gains = True
        base_force_kp_range = [200., 200.]
        base_force_kd_range = [200.0, 200.0]
        base_prop_kd = 0.1

        max_push_force_xyz_base_cmd = [-25, 25]
        max_push_force_xyz_base_ext = [-20, 20]

        force_z_base_ext_scale = 0.05

        settling_time_force_base_s = 1.0

        force_start_step = 6000

    class terrain:
        mesh_type = 'trimesh'
        hf2mesh_method = "fast"
        max_error = 0.1
        horizontal_scale = 0.05
        vertical_scale = 0.005
        border_size = 25
        height = [0.00, 0.05]
        gap_size = [0.02, 0.1]
        stepping_stone_distance = [0.02, 0.08]
        downsampled_scale = 0.075
        curriculum = False

        all_vertical = False
        no_flat = True

        static_friction = 1.0
        dynamic_friction = 1.0
        restitution = 0.

        measure_heights = True
        measured_points_x = [-0.8, -0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0., 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
        measured_points_y = [-0.5, -0.4, -0.3, -0.2, -0.1, 0., 0.1, 0.2, 0.3, 0.4, 0.5]

        selected = False
        terrain_kwargs = None
        max_init_terrain_level = 5
        terrain_length = 8.
        terrain_width = 8.
        num_rows = 10
        num_cols = 20

        terrain_dict = {"smooth slope": 0.,
                        "rough slope up": 0.,
                        "rough slope down": 0.,
                        "rough stairs up": 0.,
                        "rough stairs down": 0.,
                        "discrete": 0.,
                        "stepping stones": 0.,
                        "gaps": 0.,
                        "rough flat": 1.0,
                        "pit": 0.0,
                        "wall": 0.0}
        terrain_proportions = list(terrain_dict.values())
        slope_treshold = None
        origin_zero_z = False

    class control( LeggedRobotCfg.control ):
        control_type = 'P'
        # Substring-matched against dof names. MJCF-aligned position-servo
        # profile so policies trained in IsaacGym can be evaluated with the
        # real MuJoCo actuator path (`data.ctrl = target_q`) without changing
        # the low-level gains at sim2sim time.
        stiffness = {'hip': 50., 'thigh': 50., 'calf': 50.,
                     'joint1': 35., 'joint2': 35., 'joint3': 35.,
                     'joint4': 35., 'joint5': 35., 'joint6': 35.}  # [N*m/rad]
        damping = {'hip': 0.5, 'thigh': 0.5, 'calf': 0.5,
                   'joint1': 0., 'joint2': 0., 'joint3': 0.,
                   'joint4': 0., 'joint5': 0., 'joint6': 0.}     # [N*m*s/rad]
        action_scale = 0.25
        # joint4/joint6 only change wrist orientation for the current position /
        # force task, so keep them at the default home pose instead of letting
        # the policy exploit these null-space DOFs.
        locked_action_dof_names = ["joint4", "joint6"]
        decimation = 4

    class arm:
        init_target_ee_base = [0.2, 0.0, 0.2]
        grasp_offset = 0.08

    class asset( LeggedRobotCfg.asset ):
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/go2arm/go2arm.urdf'
        name = "go2arm"
        foot_name = "foot"
        thigh_name = "thigh"
        gripper_name = "ee_gripper_link"
        penalize_contacts_on = ["thigh", "calf", "base_link"]
        terminate_after_contacts_on = []
        armature = 0.0
        # Default-off to reproduce the Jun05_14-39-03_ training setup. When this
        # is False, _apply_passive_dof_props() explicitly zeros URDF-imported
        # damping/friction/armature so nonzero URDF dynamics do not leak in.
        enable_passive_dynamics = False
        # Passive joint dynamics copied from the UniLab MJCF. These are physical
        # joint terms, not the policy/action PD derivative gains.
        passive_damping = {'hip': 0.5, 'thigh': 0.5, 'calf': 0.5,
                           'joint1': 0.2, 'joint2': 0.2, 'joint3': 0.2,
                           'joint4': 0.1, 'joint5': 0.1, 'joint6': 0.1}
        passive_friction = {'hip': 0.2, 'thigh': 0.2, 'calf': 0.2,
                            'joint1': 1.0, 'joint2': 1.0, 'joint3': 1.0,
                            'joint4': 0.5, 'joint5': 0.5, 'joint6': 0.5}
        passive_armature = {'hip': 0.01, 'thigh': 0.01, 'calf': 0.01,
                            'joint1': 0.01, 'joint2': 0.01, 'joint3': 0.01,
                            'joint4': 0.01, 'joint5': 0.01, 'joint6': 0.01}
        # Default-off to reproduce the Jun05_14-39-03_ training setup.
        # In IsaacGym, filter=0 enables all self-collisions, filter=1 disables
        # them, and filter=-1 uses per-shape filters. To test selective
        # self-collision later, set self_collisions=-1 and
        # enable_selective_self_collisions=True.
        self_collisions = 1
        enable_selective_self_collisions = False
        selective_self_collisions = False
        self_collision_exclude_groups = [
            ("base_link", "slider_base_link", "arm_base"),
            ("base_link", "FL_hip", "FL_thigh", "FL_calf", "FL_foot"),
            ("base_link", "FR_hip", "FR_thigh", "FR_calf", "FR_foot"),
            ("base_link", "RL_hip", "RL_thigh", "RL_calf", "RL_foot"),
            ("base_link", "RR_hip", "RR_thigh", "RR_calf", "RR_foot"),
            ("link6", "eef_connect_base_link", "g2_base_link", "g2_left_link", "g2_right_link", "ee_gripper_link"),
        ]
        self_collision_exclude_pairs = [
            ("arm_base", "link1"),
            ("arm_base", "link2"),
            ("link1", "link2"),
            ("link2", "link3"),
            ("link3", "link4"),
            ("link4", "link5"),
            ("link5", "link6"),
        ]
        # Meshes are obj from MuJoCo (no SolidWorks flip needed).
        flip_visual_attachments = False

    class rewards( LeggedRobotCfg.rewards ):
        gait_vel_sigma = 2.0
        gait_force_sigma = 2.0
        kappa_gait_probs = 0.07

        only_positive_rewards = False
        tracking_sigma = 0.25
        tracking_ee_sigma = 1.0
        soft_dof_pos_limit = 0.8
        soft_dof_vel_limit = 1.
        soft_torque_limit = 0.9
        base_height_target = 0.40   # Isaac-Gym verified standing trunk height
        max_contact_force = 200.

        cycle_time = 0.64
        target_joint_pos_scale = 0.17
        target_joint_pos_thd = 0.5

        sigma_force = 1/50

        class scales:
            feet_contact_number = 2.0

            tracking_lin_vel_force_world = 2.0
            tracking_ang_vel = 1.0

            torques = -5.e-6
            stand_still = 0.5
            ref_dof_leg = 1.0
            alive = 1.5
            lin_vel_z = -1.5
            feet_air_time = 1.0
            feet_height = 1.0
            ang_vel_xy = -0.02
            dof_acc = -2.5e-7
            dof_vel = -8.e-4
            dof_acc_arm = -4.5e-7
            dof_vel_arm = -2.e-4
            collision = -5.
            action_rate = -0.02
            action_rate_arm = -0.045
            locked_action = -0.2
            dof_pos_limits = -10.0
            torque_limits = -0.005
            hip_pos = -0.5
            feet_drag = -0.0008
            feet_contact_forces = -0.001
            base_height = -2.0
            feet_pos_xy = -0.5
            feet_height_high = -15

            arm_termination = 0.
            tracking_ee_sphere = 0.
            tracking_ee_force_world = 2.0
            tracking_ee_sphere_walking = 0.0
            tracking_ee_sphere_standing = 0.0
            tracking_ee_cart = 0.
            arm_orientation = 0.
            arm_energy_abs_sum = 0.
            tracking_ee_orn = 0.
            tracking_ee_orn_ry = 0.


class Go2ArmPosForceRoughCfgPPO( LeggedRobotCfgPPO ):
    class algorithm( LeggedRobotCfgPPO.algorithm ):
        entropy_coef = 0.01
    class policy:
        actor_hidden_dims = [512, 256, 128]
        critic_hidden_dims = [512, 256, 128]
    class runner( LeggedRobotCfgPPO.runner ):
        run_name = ''
        experiment_name = 'go2arm_pos_force'
