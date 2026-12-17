# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the terms of the MDP2 cube stacking task, on its Franka environment."""

import gymnasium as gym
import isaaclab_tasks_experimental  # noqa: F401
import pytest
import torch
from isaaclab_tasks_experimental.mdp2.stack_ik_abs import mdp as stack

from isaaclab_tasks.utils import resolve_task_config

TASK = "Isaac-Stack-Cube-Franka-IK-Abs-MDP2"
NUM_ENVS = 8


def test_stacked_needs_a_standing_stack_an_open_gripper_and_cubes_at_rest():
    """Each condition of the success term fails it on its own."""

    def stacked(spacing=0.047, shift=0.0, finger=0.04, speed=0.0) -> bool:
        poses = [torch.tensor([[shift * level, 0.0, spacing * level, 0.0, 0.0, 0.0, 1.0]]) for level in range(3)]
        velocity = torch.tensor([[speed, 0.0, 0.0, 0.0, 0.0, 0.0]])
        return bool(
            stack.stacked.torch.compute(
                *poses,
                *[velocity] * 3,
                joint_pos=torch.tensor([[0.0, finger, finger]]),
                joint_ids=torch.tensor([1, 2]),
                open_position=0.04,
                **stack.stacked.params,
            )
        )

    assert stacked()
    assert not stacked(spacing=0.06) and not stacked(spacing=-0.047)  # Too far above, and below
    assert not stacked(shift=0.05)  # Beside
    assert not stacked(finger=0.03)  # Still holding
    assert not stacked(speed=0.1)  # Still moving


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Newton needs a GPU")
def test_resets_scatter_the_cubes_and_the_arm_action_reaches_its_pose():
    """A reset places the cubes apart in their range; a zero action holds the arm, and a pose moves the point
    between the fingertips there."""
    env_cfg, _ = resolve_task_config(TASK, None, overrides=["physics=newton_mjwarp"])
    env_cfg.sim.device = "cuda:0"
    env_cfg.scene.num_envs = NUM_ENVS
    env = gym.make(TASK, cfg=env_cfg).unwrapped
    columns = {term.name: term.columns for term in env.mdp.spec().observations["policy"]}
    try:
        obs, _ = env.reset(seed=0)
        cubes = obs["policy"][:, columns["cube_positions"]].reshape(NUM_ENVS, 3, 3)
        assert ((cubes[..., 0] >= 0.4) & (cubes[..., 0] <= 0.6) & (cubes[..., 1].abs() <= 0.1)).all()
        for one, other in ((0, 1), (0, 2), (1, 2)):
            assert ((cubes[:, one, :2] - cubes[:, other, :2]).norm(dim=-1) > 0.1).all()

        start = obs["policy"][:, columns["eef_pose"]].clone()
        for _ in range(10):
            obs, *_ = env.step(torch.zeros(NUM_ENVS, 8, device=env.device))
        assert (obs["policy"][:, columns["eef_pose"]][:, :3] - start[:, :3]).norm(dim=-1).max() < 1e-3

        target = torch.cat(
            [start[:, :3], torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=env.device).expand(NUM_ENVS, 4)], 1
        )
        target[:, 0] += 0.05
        for _ in range(40):
            obs, *_ = env.step(torch.cat([target, torch.ones(NUM_ENVS, 1, device=env.device)], dim=1))
        reached = obs["policy"][:, columns["eef_pose"]]
        assert (reached[:, :3] - target[:, :3]).norm(dim=-1).max() < 2e-3
        assert (reached[:, 3:].abs() - target[:, 3:]).abs().max() < 2e-2
    finally:
        env.close()
