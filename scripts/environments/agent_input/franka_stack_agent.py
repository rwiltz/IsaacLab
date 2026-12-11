# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Stack the three cubes of the Franka cube-stacking task from a separate process.

Start ``franka_stack_mdp2.py`` first. This program needs only NumPy and the client module.
"""

from __future__ import annotations

import argparse
import math

import numpy as np
from isaaclab_teleop.agent_client import DEFAULT_PORT, AgentClient

CUBE_SPACING = 0.0468
"""Vertical distance between the centers of two stacked cubes at rest [m]."""
RELEASE_GAP = 0.003
"""Height above its resting place at which a cube is released [m], so it is never pressed into the cube below."""
CLEARANCE = 0.08
"""Height above a cube center at which the end effector travels [m]."""
MAX_STEP = 0.005
"""Farthest the commanded position moves in one control step [m]; the wrist joints cannot follow faster."""
SLOW_HEIGHT = 0.015
"""Height above its release point from which a held cube descends at ``SLOW_STEP`` [m]."""
SLOW_STEP = 0.001
"""Farthest the commanded position moves in one control step over the last ``SLOW_HEIGHT`` of a placement [m]."""
MAX_TURN = 0.02
"""Farthest the commanded orientation turns in one control step [rad]."""
OPEN, CLOSE = 1.0, -1.0


class EpisodeEnded(Exception):
    """The task ended the episode, or the program that steps it stopped."""


class Arm:
    """Send end-effector targets and keep the latest observations."""

    def __init__(self, agent: AgentClient) -> None:
        self.agent = agent
        self.episodes = agent.status()["episodes"]
        self.observations = agent.observe()
        self.pose = self.observations["eef_pose"].astype(float)

    def step(self, gripper: float, steps: int = 1) -> None:
        """Hold the commanded pose and gripper value for ``steps`` control steps."""
        reply = self.agent.act(np.append(self.pose, gripper), steps=steps, observe=True)
        self.observations = reply["observations"]
        if reply["episodes"] > self.episodes or reply["stopped"]:
            raise EpisodeEnded(reply)

    def move(
        self,
        position: np.ndarray,
        orientation: np.ndarray,
        gripper: float,
        tolerance: float = 0.004,
        max_step: float = MAX_STEP,
    ) -> None:
        """Walk the commanded pose to the target, then wait for the end effector to arrive."""
        # Either sign of a quaternion is the same orientation; interpolate toward the nearer one.
        alignment = float(np.dot(self.pose[3:], orientation))
        target = np.concatenate((position, math.copysign(1.0, alignment) * orientation))
        distance = float(np.linalg.norm(position - self.pose[:3]))
        turn = 2.0 * math.acos(min(1.0, abs(alignment) / float(np.linalg.norm(self.pose[3:]))))
        count = max(1, math.ceil(distance / max_step), math.ceil(turn / MAX_TURN))
        for pose in np.linspace(self.pose, target, count + 1)[1:]:
            self.pose = pose
            self.step(gripper)
        for _ in range(40):
            if np.linalg.norm(self.observations["eef_pose"][:3] - position) < tolerance:
                return
            self.step(gripper)


def grasp_orientation(cube_orientation: np.ndarray) -> np.ndarray:
    """Return a top-down orientation [xyzw] whose fingers close across two faces of the cube."""
    x, y, z, w = cube_orientation
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    # A cube looks the same after a quarter turn, so the wrist never turns more than 45 degrees.
    yaw = (yaw + math.pi / 4.0) % (math.pi / 2.0) - math.pi / 4.0
    return np.array((math.cos(yaw / 2.0), math.sin(yaw / 2.0), 0.0, 0.0))


def stack(arm: Arm) -> None:
    """Place cube 2 on cube 1 and cube 3 on cube 2, then wait for the task to end the episode."""
    above, slow = np.array((0.0, 0.0, CLEARANCE)), np.array((0.0, 0.0, SLOW_HEIGHT))
    for upper, lower in ((1, 0), (2, 1)):
        pick = arm.observations["cube_positions"].reshape(3, 3)[upper].astype(float)
        orientation = grasp_orientation(arm.observations["cube_orientations"].reshape(3, 4)[upper])
        arm.move(pick + above, orientation, OPEN)
        arm.move(pick, orientation, OPEN)
        arm.step(CLOSE, steps=12)
        arm.move(pick + above, orientation, CLOSE)
        # Aim the held cube, not the fingertips: it sits a few millimeters off them in the grip.
        cubes = arm.observations["cube_positions"].reshape(3, 3)
        in_grip = arm.observations["eef_pose"][:3] - cubes[upper]
        place = cubes[lower] + (0.0, 0.0, CUBE_SPACING + RELEASE_GAP) + in_grip
        arm.move(place + above, orientation, CLOSE)
        # The arm overshoots the end of a fast descent by a few millimeters, enough to press on the cubes below.
        arm.move(place + slow, orientation, CLOSE)
        arm.move(place, orientation, CLOSE, tolerance=0.001, max_step=SLOW_STEP)
        arm.step(OPEN, steps=12)
        arm.move(place + above, orientation, OPEN)
    arm.step(OPEN, steps=40)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1", help="Address that the task listens on.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Port that the task listens on.")
    parser.add_argument("--episodes", type=int, default=3, help="Number of episodes to drive.")
    parser.add_argument("--stop", action="store_true", help="End the program that steps the task afterwards.")
    args = parser.parse_args()

    with AgentClient(args.host, args.port) as agent:
        print(agent.describe()["action"]["description"])
        for _ in range(args.episodes):
            try:
                stack(Arm(agent))
                # The cubes are not stacked, so start over instead of waiting for the time-out.
                reply = agent.reset()
            except EpisodeEnded as ended:
                reply = ended.args[0]
            episode = reply["last_episode"]
            ending = "stacked" if episode["terminated"] else "not stacked"
            print(f"episode {episode['index']}: {episode['length']} steps, {ending}")
            if reply["stopped"]:
                return
        if args.stop:
            agent.stop()


if __name__ == "__main__":
    main()
