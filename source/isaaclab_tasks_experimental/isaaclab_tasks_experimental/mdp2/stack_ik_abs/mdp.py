# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terms of the stacking tasks, the MDP2 counterparts of :mod:`isaaclab_tasks.contrib.stack.mdp`.

Poses are ``(x, y, z, qx, qy, qz, qw)``. The terms have Torch hooks only.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab_experimental.mdp2 import Term
from isaaclab_experimental.mdp2.rng import uniform

from isaaclab.utils import math as math_utils

if TYPE_CHECKING:
    from isaaclab.assets import Articulation

# Actions.


def _end_effector_pose_ik_torch(
    action: torch.Tensor,
    mask: torch.Tensor | None,
    robot: Articulation,
    joint_pos_target: torch.Tensor,
    joint_ids: torch.Tensor,
    body_ids: torch.Tensor,
    *,
    offset: tuple[float, float, float],
    damping: float,
) -> None:
    data = robot.data
    joints, body = joint_ids.long(), int(body_ids[0])
    root, hand = data.root_link_pose_w.torch, data.body_link_pose_w.torch[:, body]
    position, quat = math_utils.subtract_frame_transforms(root[:, :3], root[:, 3:7], hand[:, :3], hand[:, 3:7])
    lever = math_utils.quat_apply(quat, position.new_tensor(offset).expand_as(position))
    # A pose without an orientation is no target: its worlds hold their joints.
    norm = action[:, 3:7].norm(dim=-1, keepdim=True)
    target_quat = torch.where(norm > 1e-6, action[:, 3:7] / norm.clamp_min(1e-6), quat)
    error = torch.cat(math_utils.compute_pose_error(position + lever, quat, action[:, :3], target_quat), dim=-1)

    # The Jacobian of the frame in the root's axes: that of the body, moved by the lever of the offset.
    jacobian = data.body_link_jacobian_w.torch[:, body - int(robot.is_fixed_base)][:, :, joints + robot.num_base_dofs]
    to_root = math_utils.matrix_from_quat(math_utils.quat_inv(root[:, 3:7]))
    jacobian = torch.cat([to_root @ jacobian[:, :3], to_root @ jacobian[:, 3:]], dim=1)
    jacobian[:, :3] += torch.linalg.cross(jacobian[:, 3:], lever[:, :, None], dim=1)
    gram = jacobian @ jacobian.mT + damping**2 * torch.eye(6, device=error.device)
    step = (jacobian.mT @ torch.linalg.solve(gram, error[:, :, None]))[:, :, 0]

    moves = norm[:, 0] > 1e-6 if mask is None else (norm[:, 0] > 1e-6) & mask
    joint_pos = data.joint_pos.torch[:, joints]
    held = joint_pos if mask is None else torch.where(mask[:, None], joint_pos, joint_pos_target[:, joints])
    joint_pos_target[:, joints] = torch.where(moves[:, None], joint_pos + step, held)


end_effector_pose_ik = Term(
    torch=_end_effector_pose_ik_torch, shape=("worlds", 7), params={"damping": 0.01}, capturable=False
)
"""Absolute pose of an end-effector frame in the robot's root frame, like MDP1's differential inverse kinematics
action with ``command_type="pose"`` and ``ik_method="dls"``: the joints of ``joint_ids`` get the targets that move
the frame at ``offset`` [m] on the first body of ``body_ids`` towards the pose by one damped least-squares step.
Bind the articulation as ``robot`` and ``joint_pos_target`` as an output. A pose whose quaternion is zero, such as
an action of zeros, holds the joints where they are."""


# Observations and quantities.


def _frame_pose_b_torch(
    body_link_pose_w: torch.Tensor,
    root_link_pose_w: torch.Tensor,
    body_ids: torch.Tensor,
    *,
    offset: tuple[float, float, float],
) -> torch.Tensor:
    # Indexed by the tensor of ids: a single id would be read on the host, which a CUDA graph cannot capture.
    body, root = body_link_pose_w[:, body_ids][:, 0], root_link_pose_w
    position, quat = math_utils.subtract_frame_transforms(root[:, :3], root[:, 3:7], body[:, :3], body[:, 3:7])
    # Built from scalars: a hook that a CUDA graph captures must not copy a tensor from the host.
    lever = torch.stack([torch.full_like(position[:, 0], value) for value in offset], dim=-1)
    return torch.cat([position + math_utils.quat_apply(quat, lever), quat], dim=-1)


frame_pose_b = Term(torch=_frame_pose_b_torch, shape=("worlds", 7))
"""Pose in the robot's root frame of the frame at ``offset`` [m] on the first body of ``body_ids``."""


def _objects_b(root_link_pose_w: torch.Tensor, objects: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    poses = torch.stack(objects, dim=1)
    root = root_link_pose_w[:, None].expand_as(poses)
    return math_utils.subtract_frame_transforms(root[..., :3], root[..., 3:7], poses[..., :3], poses[..., 3:7])


object_positions_b = Term(
    torch=lambda root_link_pose_w, first, second, third: (
        _objects_b(root_link_pose_w, (first, second, third))[0].flatten(1)
    ),
    shape=("worlds", 9),
)
"""Positions of three objects in the robot's root frame, one after another. Bind their ``root_link_pose_w`` as
``first``, ``second`` and ``third``."""

object_orientations_b = Term(
    torch=lambda root_link_pose_w, first, second, third: (
        _objects_b(root_link_pose_w, (first, second, third))[1].flatten(1)
    ),
    shape=("worlds", 12),
)
"""Orientations of three objects in the robot's root frame, one after another, bound as for
:data:`object_positions_b`."""


# Terminations.


def _stacked_torch(
    first: torch.Tensor,
    second: torch.Tensor,
    third: torch.Tensor,
    first_vel: torch.Tensor,
    second_vel: torch.Tensor,
    third_vel: torch.Tensor,
    joint_pos: torch.Tensor,
    joint_ids: torch.Tensor,
    *,
    xy_threshold: float,
    height_diff: float,
    height_threshold: float,
    open_position: float,
    open_tolerance: float,
    max_lin_vel: float,
) -> torch.Tensor:
    stacked = torch.ones_like(first[:, 0], dtype=torch.bool)
    for lower, upper in ((first, second), (second, third)):
        offset = upper[:, :3] - lower[:, :3]
        stacked &= offset[:, :2].norm(dim=-1) < xy_threshold
        stacked &= (offset[:, 2] > 0.0) & (offset[:, 2] - height_diff < height_threshold)
    stacked &= ((joint_pos[:, joint_ids] - open_position).abs() < open_tolerance).all(dim=-1)
    for velocity in (first_vel, second_vel, third_vel):
        stacked &= velocity[:, :3].norm(dim=-1) < max_lin_vel
    return stacked


stacked = Term(
    torch=_stacked_torch,
    params={
        "xy_threshold": 0.04,
        "height_diff": 0.0468,
        "height_threshold": 0.005,
        "open_tolerance": 1e-4,
        "max_lin_vel": 0.05,
    },
)
"""Whether three objects are stacked, released, and at rest, like MDP1's ``cubes_stacked``: ``second`` is on
``first`` and ``third`` on ``second``, within ``xy_threshold`` [m] of each other's center and no more than
``height_threshold`` [m] above ``height_diff`` [m]; the gripper joints of ``joint_ids`` are within
``open_tolerance`` of ``open_position``; and every object moves slower than ``max_lin_vel`` [m/s]. Bind the objects'
``root_link_pose_w`` as ``first``, ``second``, ``third`` and their ``root_com_vel_w`` as ``first_vel``,
``second_vel``, ``third_vel``."""


# Events.


def _scatter_objects_torch(
    mask: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
    third: torch.Tensor,
    first_vel: torch.Tensor,
    second_vel: torch.Tensor,
    third_vel: torch.Tensor,
    env_origins: torch.Tensor,
    rng: torch.Tensor,
    *,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    yaw_range: tuple[float, float],
    height: float,
    min_separation: float,
    tries: int,
) -> None:
    # Draw ``tries`` layouts per world and take the first whose objects are apart, or the first one if none is.
    draws = uniform(rng, 0.0, 1.0, shape=(tries, 3, 3))
    xy = torch.stack(
        [
            x_range[0] + (x_range[1] - x_range[0]) * draws[..., 0],
            y_range[0] + (y_range[1] - y_range[0]) * draws[..., 1],
        ],
        dim=-1,
    )
    apart = torch.ones_like(draws[:, :, 0, 0], dtype=torch.bool)
    for one, other in ((0, 1), (0, 2), (1, 2)):
        apart &= (xy[:, :, one] - xy[:, :, other]).norm(dim=-1) > min_separation
    chosen = apart.float().argmax(dim=1)[:, None, None, None]
    xy = torch.gather(xy, 1, chosen.expand(-1, 1, 3, 2))[:, 0]
    yaw = (
        yaw_range[0]
        + (yaw_range[1] - yaw_range[0]) * torch.gather(draws[..., 2], 1, chosen[..., 0].expand(-1, 1, 3))[:, 0]
    )

    zero = torch.zeros_like(yaw[:, 0])
    for index, (pose, velocity) in enumerate(((first, first_vel), (second, second_vel), (third, third_vel))):
        position = torch.cat([xy[:, index] + env_origins[:, :2], env_origins[:, 2:] + height], dim=-1)
        placed = torch.cat([position, math_utils.quat_from_euler_xyz(zero, zero, yaw[:, index])], dim=-1)
        pose.copy_(torch.where(mask[:, None], placed, pose))
        velocity.copy_(torch.where(mask[:, None], torch.zeros_like(velocity), velocity))


scatter_objects = Term(torch=_scatter_objects_torch, random=True, params={"tries": 32})
"""Place three objects flat at ``height`` [m], at positions drawn from ``x_range`` and ``y_range`` [m] relative to
the environment origin and yaw angles from ``yaw_range`` [rad], more than ``min_separation`` [m] apart, and at rest:
MDP1's ``randomize_object_pose`` for three objects. Bind their ``root_link_pose_w`` as the outputs ``first``,
``second``, ``third`` and their ``root_com_vel_w`` as ``first_vel``, ``second_vel``, ``third_vel``."""
