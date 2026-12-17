# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Franka cube stacking environment, written with MDP2."""

import gymnasium as gym

gym.register(
    id="Isaac-Stack-Cube-Franka-IK-Abs-MDP2",
    entry_point="isaaclab_experimental.envs:MDP2RLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.franka_stack_env_cfg:FrankaStackEnvCfg"},
)
