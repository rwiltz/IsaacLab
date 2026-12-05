# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Attach an external agent to the arm and gripper actions of Franka cube stacking.

Select ``presets=agent`` for end-effector pose targets and gripper commands from an
external agent. Without it the task is the original absolute-pose stacking task.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab_newton.sim.schemas import MujocoRigidBodyCfg
from isaaclab_teleop import AgentSourceCfg, TeleopInputCfg

from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg
from isaaclab.utils import configclass
from isaaclab.utils import math as math_utils

from isaaclab_tasks.contrib.stack import mdp
from isaaclab_tasks.contrib.stack.config.franka.stack_ik_abs_env_cfg import FrankaCubeStackEnvCfg
from isaaclab_tasks.utils import preset

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

ACTION_DESCRIPTION = (
    "End-effector target in the robot base frame, then a gripper command: position [x, y, z] in meters"
    " of the point between the fingertips, orientation quaternion [qx, qy, qz, qw], and one gripper"
    " value (negative closes, zero or positive opens)."
)


def end_effector_pose_action(action: torch.Tensor, env: ManagerBasedRLEnv, env_ids: torch.Tensor) -> torch.Tensor:
    """Convert the agent's end-effector pose [m, xyzw] to the arm controller's hand-body target."""
    cfg = env.action_manager.get_term("arm_action").cfg
    position, orientation = action[:, :3], action[:, 3:7]
    norm = orientation.norm(dim=-1, keepdim=True)
    identity = orientation.new_tensor((0.0, 0.0, 0.0, 1.0)).expand_as(orientation)
    orientation = torch.where(norm > 1e-6, orientation / norm.clamp_min(1e-6), identity)
    # The observed end-effector frame sits at a fixed offset from the body the controller tracks.
    offset = position.new_tensor(env.scene["ee_frame"].cfg.target_frames[0].offset.pos).expand_as(position)
    pose = torch.cat((position - math_utils.quat_apply(orientation, offset), orientation), dim=-1)
    return (pose - pose.new_tensor(cfg.offset)) / pose.new_tensor(cfg.scale)


def gripper_command(action: torch.Tensor, env: ManagerBasedRLEnv, env_ids: torch.Tensor) -> torch.Tensor:
    """Select the agent's gripper value, which the binary gripper controller reads by sign."""
    return action[:, 7:8]


@configclass
class StackAgentObservationsCfg(ObservationGroupCfg):
    """Named task state in the robot base frame; the policy's observation group is unchanged."""

    eef_pose = ObservationTermCfg(func=mdp.ee_frame_pose_in_base_frame)
    cube_positions = ObservationTermCfg(func=mdp.cube_poses_in_base_frame, params={"return_key": "pos"})
    cube_orientations = ObservationTermCfg(func=mdp.cube_poses_in_base_frame, params={"return_key": "quat"})
    gripper_pos = ObservationTermCfg(func=mdp.gripper_pos)

    def __post_init__(self) -> None:
        self.concatenate_terms = False


@configclass
class FrankaStackTeleopEnvCfg(FrankaCubeStackEnvCfg):
    """Keep cube-stacking physics, controllers, observations, resets, and terminations."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.actions.arm_action.input = preset(
            default=None,
            agent=TeleopInputCfg(
                source=AgentSourceCfg(
                    action_dim=8, action_description=ACTION_DESCRIPTION, observation_groups=["agent"]
                ),
                action_adapter=end_effector_pose_action,
                env_ids=[0],
            ),
        )
        # The gripper has no source of its own, so it reads the arm input's sample.
        self.actions.gripper_action.input = preset(
            default=None, agent=TeleopInputCfg(action_adapter=gripper_command, env_ids=[0])
        )
        self.observations.agent = preset(default=None, agent=StackAgentObservationsCfg())
        # Newton has no per-body gravity switch, so without compensation the arm sags below its pose targets.
        self.scene.robot.spawn.rigid_props = [
            self.scene.robot.spawn.rigid_props,
            MujocoRigidBodyCfg(gravcomp=preset(default=None, agent=1.0)),
        ]
