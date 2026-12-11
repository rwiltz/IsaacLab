# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""An Isaac Capture device as the input of an MDP2 task's actions."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import torch
from isaaclab_experimental import mdp2

from isaaclab.sim import SimulationContext

from .isaac_teleop_cfg import CLOUDXR_STANDALONE_ENV, IsaacTeleopCfg
from .isaac_teleop_device import create_isaac_teleop_device

if TYPE_CHECKING:
    from .isaac_teleop_device import IsaacTeleopDevice


def teleop_action(
    device: IsaacTeleopCfg,
    outputs: Mapping[str, mdp2.FieldSelector],
    *,
    inputs: Mapping[str, mdp2.FieldSelector | mdp2.Entity] | None = None,
    retarget: Callable[..., torch.Tensor] | None = None,
    cloudxr_env_file: str | None = CLOUDXR_STANDALONE_ENV,
) -> mdp2.Action:
    """Return an action of an MDP2 task through which an operator gives other actions of the task.

    The action is an :class:`~isaaclab_experimental.mdp2.ExternalTerm` that polls the device once per control step,
    in the thread that steps the environment, and stands in for the policy for the actions that ``outputs`` names:

    .. code-block:: python

        actions = {
            "arm": mdp2.DirectAction(robot.joint_pos_target, ...),
            "teleop": teleop_action(se3_keyboard_teleop_cfg(), {"arm": mdp2.actions.arm}, retarget=to_arm_action),
        }

    The step waits, without advancing the physics, while the operator has paused or the device has no frame, and
    the operator's reset resets every world where the next step starts. The device starts with the first step, on
    the visualizers of the current simulation, and closes with the environment. Keyboard, gamepad and SpaceMouse
    devices are supported; a device that needs an XR presentation is not.

    Args:
        device: The Isaac Capture pipeline, such as :func:`~isaaclab_teleop.se3_keyboard_teleop_cfg`.
        outputs: The actions of the task that the operator gives, by a name each, as in ``mdp2.actions.arm``.
        inputs: The fields and scene entities that ``retarget`` reads, by argument name.
        retarget: Called with the device's action, a tensor of shape ``(device_dim,)``, and ``inputs``; returns the
            columns of the named actions for every world, shape ``(num_worlds, columns)``. Without it, every world
            gets the device's action as it is.
        cloudxr_env_file: The runtime profile of the device's own OpenXR session, which needs no headset.
    """
    source = _CaptureInput(device, tuple(inputs or ()), retarget, cloudxr_env_file)
    term = mdp2.ExternalTerm(
        compute=source.compute,
        shape=("worlds", 0),
        executor=mdp2.Executor.INLINE,  # Capture takes its frames from the thread that steps
        start=source.start,
        close=source.close,
    )
    lifecycle = {"episode_length": mdp2.episode_length, "steps": mdp2.steps}
    return mdp2.Action(term, inputs={**(inputs or {}), **lifecycle}, outputs=dict(outputs))


class _CaptureInput:
    """The device of one :func:`teleop_action`, and what its operator last asked for."""

    def __init__(
        self, cfg: IsaacTeleopCfg, inputs: tuple[str, ...], retarget: Callable | None, cloudxr_env_file: str | None
    ) -> None:
        self._cfg, self._inputs, self._retarget, self._cloudxr_env_file = cfg, inputs, retarget, cloudxr_env_file
        self._device: IsaacTeleopDevice | None = None
        self._active = True
        self._reset_step = -1  # The step whose episode start the device was last told of

    def start(self) -> None:
        sim = SimulationContext.instance()
        self._device = create_isaac_teleop_device(
            self._cfg, sim_device=sim.device, visualizers=sim.visualizers, cloudxr_env_file=self._cloudxr_env_file
        )
        self._device.__enter__()
        self._device.request_start()  # No headset sends the start that an XR session waits for

    def compute(self, post: Callable, **inputs: Any) -> torch.Tensor | None:
        device = self._device
        episode_length, step = inputs["episode_length"], int(inputs["steps"].flatten()[0])
        if step != self._reset_step and (episode_length == 0).any():
            # A world started an episode: the retargeters start over, once however often the step polls.
            self._reset_step = step
            device.notify_reset()
        action = device.advance()
        events = device.last_control_events
        if events.is_active is not None:
            self._active = events.is_active
        if events.should_reset:
            post(lambda env: (env.reset(), device.reset()))
        elif not self._active:
            return None
        if action is None:
            return None
        if self._retarget is None:
            return action.repeat(episode_length.shape[0], 1)
        return self._retarget(action, **{name: inputs[name] for name in self._inputs})

    def close(self) -> None:
        if self._device is not None:
            self._device.__exit__(None, None, None)
