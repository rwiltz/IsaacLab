# Franka Reach teleoperation

This optional task package adds Isaac Capture keyboard or Quest controller input, or an
external agent's input, to the existing Franka Reach RL configuration. It reuses the environment implementation and
controllers, registering `Isaac-Reach-Franka-Teleop` without modifying `Isaac-Reach-Franka`.

Start with [the task configuration](isaaclab_teleop_franka/franka_env_cfg.py).
The [workflow guide](../../docs/source/how-to/teleop_rl_env.rst#franka-reach-examples)
contains installation prerequisites, runnable commands, controls, and test instructions.

- `presets=diffik,keyboard`: keyboard input to the existing relative IK controller.
- `presets=diffik_abs,xr`: calibrated right Quest controller input to the existing absolute
  IK controller, with 1:1 position displacement and an operator-only XR view.
- `presets=diffik_abs,agent`: pose targets from an external agent process to the existing
  absolute IK controller.
  [`franka_reach_agent.py`](../../scripts/environments/agent_input/franka_reach_agent.py) is a minimal agent, and
  [`agent.py`](isaaclab_teleop_franka/agent.py) holds its action units and observations.
- No presets: the original joint-position controller, with no teleop input or XR view.

[XR tracking and calibration](isaaclab_teleop_franka/xr.py) live in this example package;
they do not change the shared playback loop or the controller implementation.

## Franka cube stacking with an agent

The package also registers `IsaacContrib-Stack-Cube-Franka-IK-Abs-Teleop`, which adds
`presets=agent` to the existing absolute-pose cube-stacking task without modifying it.
One agent action drives two controllers: [the task configuration](isaaclab_teleop_franka/stack_env_cfg.py)
declares the agent source on the arm action, and the gripper action reads the same sample.
[`franka_stack_agent.py`](../../scripts/environments/agent_input/franka_stack_agent.py)
picks and stacks the three cubes until the task's own
`success` term ends the episode. The
[workflow guide](../../docs/source/how-to/teleop_rl_env.rst#drive-an-arm-and-a-gripper-from-one-agent)
has the commands.
