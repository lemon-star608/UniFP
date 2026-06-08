# Go2Arm Sim2Sim and Sim2Real Notes

This document describes the current Go2 + AirBot-Play policy validation and
deployment path in this repository.

The scope is the `go2arm_pos_force` policy with:

- 12 Go2 leg joints
- 6 AirBot arm joints
- fixed gripper, no gripper DOF
- policy actions interpreted as joint position target offsets
- strict MuJoCo sim2sim runner at
  `legged_gym/scripts/sim2sim_go2arm_mujoco_strict.py`

## Training Environment vs Deployment Environment

Training uses IsaacGym and is tied to the old IsaacGym runtime:

- Python 3.8
- IsaacGym Preview 4
- GPU PhysX
- `gym_38.so`

Sim2sim and sim2real deployment do not need IsaacGym. The strict sim2sim
runner only needs:

- Python
- PyTorch
- MuJoCo
- NumPy
- this repository's policy/config code
- a trained checkpoint

This means a deployment or sim2sim machine can use a modern Python environment
such as Python 3.10 or 3.11. For a newer GPU, for example an RTX 50 series
card, avoid forcing the IsaacGym Python 3.8 environment unless you are actually
training.

The sim2sim policy can also run on CPU:

```bash
--device cpu
```

This is usually enough because the actor is small and MuJoCo runs on CPU.

## Important Files

- Training config:
  `legged_gym/envs/go2arm/go2arm_pos_force_config.py`
- Training env:
  `legged_gym/envs/go2arm/legged_robot_go2arm_pos_force.py`
- Strict MuJoCo sim2sim:
  `legged_gym/scripts/sim2sim_go2arm_mujoco_strict.py`
- MuJoCo asset:
  `resources/robots/go2arm/mujoco/go2_with_arm_unilab_base_quat_training.xml`
- URDF training asset:
  `resources/robots/go2arm/go2arm.urdf`
- Policy model class:
  `legged_gym/b2_gym_learn/ppo_cse_pf/actor_critic.py`

## Current Go2Arm Control Contract

The policy outputs 18 actions. They are not raw torques.

The training-side PD law is:

```text
target_position = default_dof_pos + action * motor_strength * action_scale
torque = kp * (target_position - q) - kd * qd
torque = clip(torque, -torque_limit, torque_limit)
```

The strict MuJoCo sim2sim runner uses the same action-to-position-target
mapping:

```text
target_position = default_dof_pos + action * action_scale
```

Then it sends the target to the MJCF actuator path. This is the preferred
sim2real-like mode because the policy still outputs joint position targets,
matching the intended robot deployment interface.

## Current Joint Defaults

The current arm home/default pose is:

```text
joint1 =  0.0
joint2 = -0.5
joint3 =  0.5
joint4 =  1.6
joint5 =  0.0
joint6 = -1.6
```

Training reset applies arm randomization around this pose:

```text
arm reset randomization = Uniform(-0.3, 0.3) rad per arm joint
```

Sim2sim reset is deterministic. It sets qpos to `default_dof_pos`; it does not
apply the training reset randomization.

## Current Action Scales

The global action scale remains:

```text
action_scale = 0.25
```

The arm overrides are:

```text
joint1 = 0.12
joint2 = 0.12
joint3 = 0.12
joint4 = 0.12
joint5 = 0.12
joint6 = 0.12
```

The leg joints still use the global `0.25`.

The arm overrides are intentionally conservative. They reduce the chance that
the current Kp/Kd profile immediately saturates the arm torque limits.

## Current PD and Torque Limits

Training config PD gains:

```text
legs:
  kp = 60
  kd = 2.0

arm:
  kp = [95, 115, 100, 52, 54, 55]
  kd = [3.5, 3.8, 2.5, 1.5, 1.5, 1.5]
```

MuJoCo actuator force limits used by strict sim2sim:

```text
legs:       24 Nm each
joint1-3:  24 Nm each
joint4-6:   8 Nm each
```

With arm action scale `0.12`, the static proportional torque request at
`action = 1` is approximately:

```text
joint1: 95  * 0.12 = 11.40 Nm
joint2: 115 * 0.12 = 13.80 Nm
joint3: 100 * 0.12 = 12.00 Nm
joint4: 52  * 0.12 =  6.24 Nm
joint5: 54  * 0.12 =  6.48 Nm
joint6: 55  * 0.12 =  6.60 Nm
```

Velocity damping can still consume torque margin:

```text
torque = kp * position_error - kd * qd
```

So low action scale reduces, but does not completely eliminate, torque-limit
events under external disturbances.

## Running Strict Sim2Sim

Example:

```bash
/root/gpufree-data/conda/envs/unifp/bin/python \
  legged_gym/scripts/sim2sim_go2arm_mujoco_strict.py \
  --load-run <RUN_NAME> \
  --checkpoint-iter <ITER> \
  --viewer \
  --realtime \
  --device cpu
```

For example:

```bash
/root/gpufree-data/conda/envs/unifp/bin/python \
  legged_gym/scripts/sim2sim_go2arm_mujoco_strict.py \
  --load-run Jun07_13-17-46_go2arm_home_reset03_sc_armscale012_force5000 \
  --checkpoint-iter 6200 \
  --viewer \
  --realtime \
  --device cpu
```

You can also pass a direct checkpoint:

```bash
python legged_gym/scripts/sim2sim_go2arm_mujoco_strict.py \
  --checkpoint logs/go2arm_pos_force/<RUN_NAME>/model_<ITER>.pt \
  --viewer \
  --realtime \
  --device cpu
```

Useful arguments:

```text
--model              MJCF model path
--checkpoint         direct checkpoint path
--load-run           run directory under logs/go2arm_pos_force
--checkpoint-iter    checkpoint iteration, or -1 for latest
--device             cpu or cuda device for policy inference
--steps              number of policy steps
--print-every        print interval
--fail-on-fall       exit nonzero on fall
--viewer             open MuJoCo viewer
--realtime           pace sim to realtime
```

## Sim2Sim Keyboard Controls

Base velocity command:

```text
W / S       vx + / vx -
A / D       vy + / vy -
Q / E       yaw + / yaw -
X           stop base command
```

End-effector spherical target command:

```text
I / K       radius + / radius -
U / O       pitch + / pitch -
J / L       yaw + / yaw -
M           home EE command
```

External force pulses:

```text
ArrowUp     base Fx +
ArrowDown   base Fx -
ArrowLeft   base Fy +
ArrowRight  base Fy -
F           EE Fx +
V           EE Fz -
```

The current pulse duration is:

```text
1.0 second
```

The force magnitudes are read from the training config:

```text
base external force magnitude = abs(max_push_force_xyz_base_ext[1])
EE external force magnitude   = abs(max_push_force_xyz_gripper_ext[1])
```

## EE Command vs Actual EE Position

`commands[3:6]` is the commanded end-effector target in spherical coordinates:

```text
[radius, pitch, yaw]
```

It is not the actual measured end-effector position.

The sim2sim print line:

```text
ee=[...]
```

prints the command:

```python
commands[3:6]
```

It does not print the actual MuJoCo endpoint position.

The training config currently defines:

```text
init_pos_start = [0.5, np.pi/4, 0]
init_pos_end   = [0.5, 0,       0]
```

In training, reset creates an initial trajectory from `init_pos_start` to
`init_pos_end`.

The current strict sim2sim runner does not automatically reproduce this initial
trajectory. It initializes `commands[3:6]` to `init_pos_start` and holds that
target unless changed by keyboard input. If the arm still moves toward a
different pose at startup, that is coming from the policy action, not from an
explicit sim2sim EE trajectory.

## Force Commands vs External Forces

The policy observation contains 15 command values:

```text
0:3    base velocity command
3:6    EE spherical position command
6:9    EE orientation command
9:12   EE force command
12:15  base force command
```

For real deployment, if you do not plan to command target forces, keep the force
command slots zero:

```text
commands[9:15] = 0
```

This is what strict sim2sim does for keyboard external force pulses.

External forces are different. They are physical disturbances applied in the
simulator or experienced by the robot. They are not command inputs. Training
with external forces can improve robustness, but force commands should only be
trained if the real deployment will actually use them.

## Sim2Real Deployment Interface

The recommended real robot deployment contract is:

Inputs to the policy:

```text
base orientation / projected gravity
base angular velocity
joint positions relative to default
joint velocities
last actions
gait phase
command vector
history stack
```

Outputs from the policy:

```text
18 action values
```

The low-level controller should convert actions to joint position targets:

```text
q_target = q_default + action * action_scale
```

Use the same joint order as training and sim2sim:

```text
FL_hip_joint
FL_thigh_joint
FL_calf_joint
FR_hip_joint
FR_thigh_joint
FR_calf_joint
RL_hip_joint
RL_thigh_joint
RL_calf_joint
RR_hip_joint
RR_thigh_joint
RR_calf_joint
joint1
joint2
joint3
joint4
joint5
joint6
```

Real robot controllers should enforce:

```text
joint position limits
joint velocity limits
torque/current limits
watchdog timeout
emergency stop
```

Do not send raw policy actions directly to motors as torques.

## Recommended Sim2Real Checklist

Before running on hardware, confirm:

- Joint order matches the list above exactly.
- Joint sign conventions match sim2sim.
- Default joint angles match `go2arm_pos_force_config.py`.
- Arm action scales match the training config.
- Real low-level PD gains are known and stable.
- Real torque/current limits are enforced below hardware-safe values.
- Command vector scaling matches training.
- Force command slots are zero if not used.
- Observation history is initialized consistently.
- Control frequency matches training:

```text
sim dt       = cfg.sim.dt
decimation   = cfg.control.decimation
control dt   = cfg.sim.dt * cfg.control.decimation
```

- First test uses zero base velocity command.
- First test keeps EE command near the trained workspace.
- First test has no external force.
- Then test small base commands.
- Then test small EE command changes.
- Only after that test disturbance robustness.

## Common Failure Modes

Policy immediately moves the arm at startup:

- The policy may have learned a startup behavior from training.
- The actual reset joint pose is not necessarily equal to the EE command.
- Print both commanded EE sphere and actual FK endpoint sphere to debug.

Sim2sim is good but play is bad:

- Play uses IsaacGym and the training env dynamics.
- Sim2sim uses MuJoCo MJCF actuators.
- Check PD gains, torque limits, passive dynamics, self-collisions, and action
  scale alignment.

Torque-limit reward remains high:

- Lower action scale can reduce proportional torque demand.
- Damping torque from `kd * qd` can still saturate under fast motion or external
  disturbances.
- Check arm action rate, arm velocity, and collision terms together.

Performance improves before force perturbations but gets worse after:

- The force curriculum changes the data distribution.
- Force command training may be unnecessary for real deployment.
- Separate EE external force, base external force, and force command ablations.

## Suggested Force Curriculum Ablation

For deployment without force command inputs, the preferred ablation is:

```text
resume from a pre-force checkpoint, preferably model_4800.pt

5000-6000:
  no EE/base force

6000-9000:
  EE external force only
  no EE force command
  no base force

9000+:
  EE external force
  base external force
  no EE/base force command
```

Keep `zero_vel_cmd_prob_after_force` separate from the force schedule if the
goal is to isolate the effect of external force. Otherwise the command
distribution shift is mixed with the disturbance curriculum.

The current code has a single `force_start_step` gate. The staged schedule above
requires splitting the gates for EE external force, base external force, and
force commands.

## Training Command Reference

Current full training command template:

```bash
PYTHONPATH=/root/gpufree-data/UniFP/isaacgym/python \
LD_LIBRARY_PATH=/root/gpufree-data/conda/envs/unifp/lib \
TORCH_EXTENSIONS_DIR=/tmp/torch_extensions \
MPLCONFIGDIR=/tmp/matplotlib \
WANDB_MODE=offline \
/root/gpufree-data/conda/envs/unifp/bin/python \
  legged_gym/scripts/train_b2z1posforce.py \
  --task=go2arm_pos_force \
  --num_envs=4096 \
  --max_iterations=15000 \
  --headless \
  --force_start_step 5000 \
  --enable_selective_self_collisions \
  --run_name go2arm_home_reset03_sc_armscale012_force5000
```

When resuming, remember that `--max_iterations` is additional training
iterations, not the final absolute iteration number. For example, resuming from
`model_5000.pt` with `--max_iterations 10000` trains to iteration 15000.

Example resume:

```bash
PYTHONPATH=/root/gpufree-data/UniFP/isaacgym/python \
LD_LIBRARY_PATH=/root/gpufree-data/conda/envs/unifp/lib \
TORCH_EXTENSIONS_DIR=/tmp/torch_extensions \
MPLCONFIGDIR=/tmp/matplotlib \
WANDB_MODE=offline \
/root/gpufree-data/conda/envs/unifp/bin/python \
  legged_gym/scripts/train_b2z1posforce.py \
  --task=go2arm_pos_force \
  --num_envs=4096 \
  --max_iterations=10000 \
  --headless \
  --resume \
  --load_run <RUN_NAME> \
  --checkpoint 5000 \
  --force_start_step 6000 \
  --enable_selective_self_collisions \
  --run_name <NEW_RUN_NAME>
```
