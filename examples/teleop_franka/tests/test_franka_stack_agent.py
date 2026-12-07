# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Agent input on the arm and gripper of the Franka cube-stacking task, without a simulator."""

from types import SimpleNamespace

import gymnasium as gym
import pytest
import torch
from isaaclab_teleop import AgentSourceCfg

from isaaclab.utils import to_dict, validate

from isaaclab_tasks.utils import resolve_task_config

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

ORIGINAL = "IsaacContrib-Stack-Cube-Franka-IK-Abs"
EXAMPLE = "IsaacContrib-Stack-Cube-Franka-IK-Abs-Teleop"


@pytest.mark.parametrize("agent", [False, True])
def test_agent_preset_preserves_the_original_stacking_task(agent):
    import isaaclab_teleop_franka  # noqa: F401

    # Explicit overrides keep the resolver from reading the test runner's command line.
    overrides = ["physics=ovphysx"]
    original, _ = resolve_task_config(ORIGINAL, None, overrides=overrides)
    example, _ = resolve_task_config(EXAMPLE, None, overrides=overrides + (["presets=agent"] if agent else []))
    validate(example)

    arm, gripper = example.actions.arm_action.input, example.actions.gripper_action.input
    assert (arm is not None, gripper is not None, example.observations.agent is not None) == (agent,) * 3
    if agent:
        # One source drives both controllers: the arm declares it and the gripper shares its sample.
        assert isinstance(arm.source, AgentSourceCfg) and gripper.source is None
    example_dict, original_dict = to_dict(example), to_dict(original)
    for term in ("arm_action", "gripper_action"):
        example_dict["actions"][term]["input"] = None
    example_dict["observations"].pop("agent")
    physx_body, mujoco_body = example_dict["scene"]["robot"]["spawn"]["rigid_props"]
    assert mujoco_body["gravcomp"] == (1.0 if agent else None)
    example_dict["scene"]["robot"]["spawn"]["rigid_props"] = physx_body
    assert example_dict == original_dict
    assert gym.spec(EXAMPLE).entry_point == gym.spec(ORIGINAL).entry_point


def test_agent_action_reaches_the_arm_and_gripper_controllers_in_their_own_inputs():
    """The agent sends the fingertip point and a gripper value; the arm controller tracks the hand body."""
    import isaaclab_teleop_franka  # noqa: F401
    from isaaclab_teleop_franka.stack_env_cfg import end_effector_pose_action, gripper_command

    cfg, _ = resolve_task_config(EXAMPLE, None, overrides=["presets=agent"])
    assert cfg.actions.arm_action.input.action_adapter is end_effector_pose_action
    assert cfg.actions.gripper_action.input.action_adapter is gripper_command
    assert cfg.actions.arm_action.input.source.action_dim == 8
    env = SimpleNamespace(
        action_manager=SimpleNamespace(get_term=lambda name: SimpleNamespace(cfg=cfg.actions.arm_action)),
        scene={"ee_frame": SimpleNamespace(cfg=cfg.scene.ee_frame)},
    )
    fingertip_offset = cfg.scene.ee_frame.target_frames[0].offset.pos[2]
    # Pointing straight down with a non-unit quaternion, then level with a zero quaternion.
    actions = torch.tensor([[0.5, 0.1, 0.02, 2.0, 0.0, 0.0, 0.0, -1.0], [0.4, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0, 1.0]])
    env_ids = torch.tensor([0, 1])

    torch.testing.assert_close(
        end_effector_pose_action(actions.clone(), env, env_ids),
        torch.tensor(
            [
                [0.5, 0.1, 0.02 + fingertip_offset, 1.0, 0.0, 0.0, 0.0],
                [0.4, 0.0, 0.3 - fingertip_offset, 0.0, 0.0, 0.0, 1.0],
            ]
        ),
    )
    torch.testing.assert_close(gripper_command(actions.clone(), env, env_ids), torch.tensor([[-1.0], [1.0]]))


def test_grasp_orientation_points_down_and_follows_the_cube_within_a_quarter_turn():
    import importlib.util
    import math
    from pathlib import Path

    script = Path(__file__).parents[3] / "scripts" / "environments" / "agent_input" / "franka_stack_agent.py"
    spec = importlib.util.spec_from_file_location("franka_stack_agent", script)
    stack_agent = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stack_agent)

    for cube_yaw, wrist_yaw in ((0.0, 0.0), (0.5, 0.5), (1.0, 1.0 - math.pi / 2.0), (-2.0, math.pi / 2.0 - 2.0)):
        cube = (0.0, 0.0, math.sin(cube_yaw / 2.0), math.cos(cube_yaw / 2.0))
        expected = (math.cos(wrist_yaw / 2.0), math.sin(wrist_yaw / 2.0), 0.0, 0.0)
        assert stack_agent.grasp_orientation(cube) == pytest.approx(expected, abs=1e-9)
