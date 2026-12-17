# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Let an agent in another process stack the cubes of the MDP2 Franka stacking task.

The task is ``Isaac-Stack-Cube-Franka-IK-Abs-MDP2`` with one more action, through which the agent gives the pose of
the end effector and the gripper command, and which waits for its commands. The agent reads the end effector's pose,
the gripper's joints, and the cubes' poses, which come from the simulator's state. The zero-action agent steps the
task; start ``franka_stack_agent.py`` next to it:

.. code-block:: bash

    uv run --extra teleop python scripts/environments/agent_input/franka_stack_mdp2.py --viz newton
    uv run --extra teleop python scripts/environments/agent_input/franka_stack_agent.py --stop
"""

# Warp captures ``enable_backward`` when a module is created, which happens at import
# time, so it has to be set before importing anything that defines Warp kernels.
# Isaac Lab does not use Warp autodiff; skipping adjoint codegen roughly halves the
# time spent building kernels on a cold kernel cache.
import warp as wp

wp.config.enable_backward = False

import argparse  # noqa: E402
import sys  # noqa: E402

import gymnasium as gym  # noqa: E402
from isaaclab_experimental import mdp2  # noqa: E402
from isaaclab_tasks_experimental.mdp2.stack_ik_abs.config.franka.franka_stack_env_cfg import (  # noqa: E402
    TASK,
    FrankaStackEnvCfg,
)
from isaaclab_teleop import agent_action  # noqa: E402
from isaaclab_teleop.agent_client import DEFAULT_PORT  # noqa: E402

from isaaclab.utils import replace  # noqa: E402

from isaaclab_rl.entrypoints import run_zero_agent_cli  # noqa: E402

TASK_ID = "Isaac-Stack-Cube-Franka-Agent-MDP2"
ACTION_DESCRIPTION = (
    "End-effector target in the robot base frame, then a gripper command: position [x, y, z] in meters"
    " of the point between the fingertips, orientation quaternion [qx, qy, qz, qw], and one gripper"
    " value (negative closes, positive opens)."
)


def main(argv: list[str] | None = None) -> int:
    """Register the task and step it with the zero-action agent, whose actions the agent replaces."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], epilog="Other options go to the zero agent.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Port that the agent connects to.")
    parser.add_argument("--seed", type=int, default=None, help="Seed of the cubes' layouts.")
    args, zero_agent_args = parser.parse_known_args(sys.argv[1:] if argv is None else argv)

    def env_cfg() -> FrankaStackEnvCfg:
        agent = agent_action(
            {"arm": mdp2.actions.arm_action, "gripper": mdp2.actions.gripper_action},
            8,
            inputs={
                name: getattr(mdp2.quantities, name)
                for name in ("eef_pose", "cube_positions", "cube_orientations", "gripper_pos")
            },
            action_description=ACTION_DESCRIPTION,
            port=args.port,
        )
        return FrankaStackEnvCfg(seed=args.seed, task=replace(TASK, actions={**TASK.actions, "agent": agent}))

    gym.register(
        id=TASK_ID,
        entry_point="isaaclab_experimental.envs:MDP2RLEnv",
        disable_env_checker=True,
        kwargs={"env_cfg_entry_point": env_cfg},
    )
    return run_zero_agent_cli(["--task", TASK_ID, "--num_envs", "1", *zero_agent_args])


if __name__ == "__main__":
    raise SystemExit(main())
