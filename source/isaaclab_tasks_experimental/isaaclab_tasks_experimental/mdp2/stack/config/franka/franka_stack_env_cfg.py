# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Franka cube stacking on MDP2, with the pose of its end effector as the arm action.

The MDP2 counterpart of ``IsaacContrib-Stack-Cube-Franka-IK-Abs``. The arm action is the pose of the point between
the fingertips in the robot's base frame, and the gripper action closes the fingers where it is negative.
"""

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp
from isaaclab_newton.sim.schemas import MujocoRigidBodyCfg

from isaaclab.assets import ArticulationCfg
from isaaclab.utils import configclass, replace

from isaaclab_tasks.utils import preset

from isaaclab_assets.robots import FRANKA_PANDA_HIGH_PD_CFG

from ... import mdp as stack
from ...stack_env_cfg import StackEnvCfg, StackSceneCfg

FINGERTIP_OFFSET = (0.0, 0.0, 0.1034)
"""Position of the point between the fingertips in the frame of the hand body [m]."""
OPEN_POSITION = 0.04
"""Position of each finger joint of the open gripper [m]."""

FRANKA_ROBOT_CFG = replace(
    FRANKA_PANDA_HIGH_PD_CFG,
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=replace(
        FRANKA_PANDA_HIGH_PD_CFG.spawn,
        variants={**FRANKA_PANDA_HIGH_PD_CFG.spawn.variants, "Physics": preset(default="mujoco", ovphysx="physx")},
        # Newton has no switch for a body's gravity, which the stiff arm of PhysX has off: its motors carry the links.
        rigid_props=[FRANKA_PANDA_HIGH_PD_CFG.spawn.rigid_props, MujocoRigidBodyCfg(gravcomp=1.0)],
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={
            "panda_joint1": 0.0444,
            "panda_joint2": -0.1894,
            "panda_joint3": -0.1107,
            "panda_joint4": -2.5148,
            "panda_joint5": 0.0044,
            "panda_joint6": 2.3775,
            "panda_joint7": 0.6952,
            "panda_finger_joint.*": OPEN_POSITION,
        }
    ),
)

robot = mdp2.Entity("robot")
scene = mdp2.Entity("scene")
cubes = [mdp2.Entity(name) for name in ("cube_1", "cube_2", "cube_3")]
arm = robot.joints("panda_joint.*")
fingers = robot.joints("panda_finger_joint.*")
hand = robot.bodies("panda_hand")

cube_poses = dict(zip(("first", "second", "third"), (entity.root_link_pose_w for entity in cubes)))
cube_velocities = dict(zip(("first_vel", "second_vel", "third_vel"), (entity.root_com_vel_w for entity in cubes)))
end_effector = {
    "body_link_pose_w": robot.body_link_pose_w,
    "root_link_pose_w": robot.root_link_pose_w,
    "body_ids": hand,
}
in_base_frame = {"root_link_pose_w": robot.root_link_pose_w, **cube_poses}


def reset_joints(joint_ids: mdp2.SubsetSelector, position_range: tuple[float, float]) -> mdp2.Event:
    """Return an event that offsets the joints' positions from their defaults by uniform samples."""
    return mdp2.Event(
        mdp.reset_joints,
        inputs={
            "default_joint_pos": robot.default_joint_pos,
            "default_joint_vel": robot.default_joint_vel,
            "soft_joint_pos_limits": robot.soft_joint_pos_limits,
            "soft_joint_vel_limits": robot.soft_joint_vel_limits,
            "joint_ids": joint_ids,
        },
        outputs={"joint_pos": robot.joint_pos, "joint_vel": robot.joint_vel},
        params={"offset": (position_range, (0.0, 0.0))},
    )


TASK = mdp2.TaskCfg(
    actions={
        "arm_action": mdp2.Action(
            stack.end_effector_pose_ik,
            inputs={"robot": robot, "joint_ids": arm, "body_ids": hand},
            outputs={"joint_pos_target": robot.joint_pos_target},
            params={"offset": FINGERTIP_OFFSET},
        ),
        "gripper_action": mdp2.Action(
            mdp.binary_joint_position,
            inputs={"joint_ids": fingers},
            outputs={"joint_pos_target": robot.joint_pos_target},
            params={"open_position": OPEN_POSITION, "close_position": 0.0, "threshold": 0.0, "close_above": False},
        ),
    },
    quantities={
        "eef_pose": mdp2.Quantity(stack.frame_pose_b, inputs=end_effector, params={"offset": FINGERTIP_OFFSET}),
        "cube_positions": mdp2.Quantity(stack.object_positions_b, inputs=in_base_frame),
        "cube_orientations": mdp2.Quantity(stack.object_orientations_b, inputs=in_base_frame),
        "gripper_pos": mdp2.Quantity(mdp.joint_pos, inputs={"joint_pos": robot.joint_pos, "joint_ids": fingers}),
    },
    observations={
        "policy": {
            "actions": mdp2.Observation(mdp.last_action, inputs={"actions": mdp2.last_action}),
            "joint_pos": mdp2.Observation(
                mdp.joint_pos_rel,
                inputs={
                    "joint_pos": robot.joint_pos,
                    "default_joint_pos": robot.default_joint_pos,
                    "joint_ids": robot.joints(".*"),
                },
            ),
            "joint_vel": mdp2.Observation(
                mdp.joint_vel_rel,
                inputs={
                    "joint_vel": robot.joint_vel,
                    "default_joint_vel": robot.default_joint_vel,
                    "joint_ids": robot.joints(".*"),
                },
            ),
            "eef_pose": mdp2.Observation(stack.frame_pose_b, inputs=end_effector, params={"offset": FINGERTIP_OFFSET}),
            "cube_positions": mdp2.Observation(stack.object_positions_b, inputs=in_base_frame),
            "cube_orientations": mdp2.Observation(stack.object_orientations_b, inputs=in_base_frame),
        }
    },
    terminations={
        "success": mdp2.Termination(
            stack.stacked,
            inputs={**cube_poses, **cube_velocities, "joint_pos": robot.joint_pos, "joint_ids": fingers},
            # Newton holds a cube at rest about 6 mm off the one below, where MDP1 allows 5 mm for PhysX.
            params={"open_position": OPEN_POSITION, "height_threshold": 0.01},
        ),
        "time_out": mdp2.TimeLimit(episode_length_s=30.0),
        # A cube that falls off the table ends the episode as a time-out, so that only a standing stack terminates it.
        **{
            f"{entity.name}_dropped": mdp2.Termination(
                mdp.root_height_below_minimum,
                inputs={"root_link_pose_w": entity.root_link_pose_w},
                params={"minimum_height": -0.05},
                time_out=True,
            )
            for entity in cubes
        },
    },
    events={
        "reset_arm": reset_joints(arm, (-0.02, 0.02)),
        "reset_fingers": reset_joints(fingers, (0.0, 0.0)),
        "scatter_cubes": mdp2.Event(
            stack.scatter_objects,
            inputs={"env_origins": scene.env_origins},
            outputs={**cube_poses, **cube_velocities},
            params={
                "x_range": (0.4, 0.6),
                "y_range": (-0.1, 0.1),
                "yaw_range": (-1.0, 1.0),
                "height": 0.0203,
                "min_separation": 0.1,
            },
        ),
    },
)


@configclass
class FrankaStackSceneCfg(StackSceneCfg):
    robot: ArticulationCfg = FRANKA_ROBOT_CFG


@configclass
class FrankaStackEnvCfg(StackEnvCfg):
    scene: FrankaStackSceneCfg = FrankaStackSceneCfg(num_envs=1, env_spacing=2.5)
    task: mdp2.TaskCfg = TASK
