# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for an external agent as the input of an MDP2 task, on Cartpole with the client over a socket."""

import socket
import threading
import time
from collections.abc import Callable
from typing import Any

import gymnasium as gym
import isaaclab_tasks_experimental  # noqa: F401
import pytest
import torch
from isaaclab_experimental import mdp2
from isaaclab_teleop import AgentClient, AgentError, agent_action
from isaaclab_teleop.agent_client import encode_message

from isaaclab.utils import replace

from isaaclab_tasks.utils import resolve_task_config

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Newton needs a GPU")

TASK = "Isaac-Cartpole-MDP2"
NUM_ENVS = 2
CALLER = 0.25  # The action that the program stepping the task passes, as a policy would


def make_env(**options):
    """Return Cartpole with an agent giving its cart action, and the port that the agent connects to."""
    with socket.create_server(("127.0.0.1", 0)) as free:
        port = free.getsockname()[1]
    env_cfg, _ = resolve_task_config(TASK, None, overrides=["physics=newton_mjwarp"])
    env_cfg.sim.device = "cuda:0"
    env_cfg.scene.num_envs = NUM_ENVS
    agent = agent_action(
        {"cart": mdp2.actions.joint_effort},
        1,
        inputs={"joint_pos": mdp2.Entity("robot").joint_pos},
        action_description="cart effort",
        port=port,
        timeout=30.0,
        **options,
    )
    env_cfg.task = replace(env_cfg.task, actions={**env_cfg.task.actions, "agent": agent})
    return gym.make(TASK, cfg=env_cfg).unwrapped, port


def run_agent(port: int, script: Callable[[AgentClient], Any]) -> tuple[threading.Thread, dict]:
    """Start ``script`` with a connected client in a thread, which stops the stepping program when it is done."""
    outcome = {}

    def agent() -> None:
        with AgentClient(port=port, timeout_s=30.0) as client:
            try:
                outcome["result"] = script(client)
            except BaseException as error:
                outcome["error"] = error
            client.stop()

    thread = threading.Thread(target=agent, daemon=True)
    thread.start()
    return thread, outcome


def step_until_stopped(env, thread: threading.Thread, outcome: dict) -> Any:
    """Step the task as a program would until the agent stops it, and return what the agent's script returned."""
    with pytest.raises(SystemExit) as stopped:
        while True:
            env.step(torch.full((NUM_ENVS, 1), CALLER, device=env.device))
    assert stopped.value.code == 0
    thread.join(timeout=30.0)
    if "error" in outcome:
        raise outcome["error"]
    return outcome["result"]


def test_agent_reads_the_task_and_gives_its_action_for_the_steps_it_asks():
    """The agent reads the first world's observations and gives the action of every world, which the task's own
    action scales; a waiting task steps only for the agent's commands."""

    def script(agent: AgentClient):
        info, before = agent.describe(), agent.observe()
        acted = agent.act([0.5], steps=3, observe=True)
        actions = env.state.actions.torch.clone()
        effort = env.scene["robot"].data.joint_effort_target.torch[:, 0].clone()
        return info, before, acted, actions, effort, agent.status()

    env, port = make_env()
    try:
        env.reset()
        info, before, acted, actions, effort, status = step_until_stopped(env, *run_agent(port, script))
    finally:
        env.close()
    assert info["action"] == {"dim": 1, "description": "cart effort"} and info["wait"]
    assert info["observation_shapes"] == {"joint_pos": [2]} and info["step_dt"] == pytest.approx(env.step_dt)
    assert before["joint_pos"].shape == (2,) and (info["step"], info["episodes"]) == (0, 0)
    assert (acted["applied_steps"], acted["step"], acted["episode_step"], acted["reset"]) == (3, 3, 3, False)
    assert acted["observations"]["joint_pos"][0] != before["joint_pos"][0]  # The cart moved
    assert (actions == 0.5).all() and (effort == 50.0).all()
    assert status["step"] == 3  # No step ran between the agent's requests


def test_invalid_requests_are_refused_and_the_connection_goes_on():
    """A request that the task cannot serve gets an error, and the agent can go on with the next one."""

    def script(agent: AgentClient):
        errors = []
        for request in (
            lambda: agent.act([0.5, 0.5]),
            lambda: agent.act([float("nan")]),
            lambda: agent.act([0.5], steps=None),
            lambda: agent.observe(["joint_vel"]),
            lambda: agent.release(),
        ):
            with pytest.raises(AgentError) as refused:
                request()
            errors.append(str(refused.value))
        return errors, agent.act([0.5])["applied_steps"]

    env, port = make_env()
    try:
        env.reset()
        errors, applied = step_until_stopped(env, *run_agent(port, script))
    finally:
        env.close()
    expected = (
        "Actions have shape (2,)",
        "Actions must be finite",
        "A held command never completes",
        "Observations must be a list of names among ['joint_pos']",
        "An MDP2 task cannot take its actions back",
    )
    assert all(error.startswith(start) for error, start in zip(errors, expected, strict=True)), errors
    assert applied == 1


def test_episodes_end_by_the_agent_and_by_the_task():
    """The agent's reset starts new episodes after one more step, and an episode that the task ends cuts the agent's
    command short; both report the episode that ended."""

    def script(agent: AgentClient):
        agent.act([0.0], steps=2)
        asked = agent.reset()
        pushed = agent.act([1.0], steps=1000)  # The cart leaves its range long before
        return asked, pushed

    env, port = make_env()
    try:
        env.reset()
        asked, pushed = step_until_stopped(env, *run_agent(port, script))
    finally:
        env.close()
    assert (asked["reset"], asked["applied_steps"], asked["episodes"], asked["episode_step"]) == (True, 1, 1, 0)
    assert asked["last_episode"] == {"index": 0, "length": 3, "terminated": False, "time_out": False}
    assert pushed["reset"] and pushed["applied_steps"] < 1000 and pushed["episodes"] == 2
    assert pushed["last_episode"] == {
        "index": 1,
        "length": pushed["applied_steps"],
        "terminated": True,
        "time_out": False,
    }


def test_task_that_does_not_wait_steps_on_and_takes_the_latest_command():
    """Without waiting, the steps go on with the caller's action until the agent's first command, which then holds
    until the next one."""

    def script(agent: AgentClient):
        first = agent.status()["step"]
        agent.act([0.5], steps=None, wait=False)
        return first, agent.act([0.75], steps=2)

    env, port = make_env(wait=False)
    try:
        env.reset()
        for _ in range(3):
            env.step(torch.full((NUM_ENVS, 1), CALLER, device=env.device))
        assert (env.state.actions.torch == CALLER).all()
        thread, outcome = run_agent(port, script)
        seen = []
        with pytest.raises(SystemExit):
            while True:
                env.step(torch.full((NUM_ENVS, 1), CALLER, device=env.device))
                seen.append(float(env.state.actions.torch[0, 0]))
        thread.join(timeout=30.0)
    finally:
        env.close()
    first, replaced = outcome["result"]
    assert first >= 3  # The steps before the agent connected
    assert replaced["applied_steps"] >= 2 and not replaced["reset"]
    # Each action holds from the step after its command until the next command's.
    assert sorted(set(seen), key=seen.index) == [CALLER, 0.5, 0.75]


def test_stop_ends_the_program_although_the_agent_disconnects_at_once():
    """A stop request ends the stepping program even when its agent is gone before the task reads it."""

    def agent() -> None:
        for _ in range(300):  # The task listens from its first step on
            try:
                connection = socket.create_connection(("127.0.0.1", port))
            except ConnectionRefusedError:
                time.sleep(0.1)
                continue
            with connection:
                connection.sendall(encode_message({"op": "stop"}))
            return

    env, port = make_env()
    try:
        env.reset()
        thread = threading.Thread(target=agent, daemon=True)
        thread.start()
        with pytest.raises(SystemExit) as stopped:
            for _ in range(3):
                env.step(torch.full((NUM_ENVS, 1), CALLER, device=env.device))
        assert stopped.value.code == 0
        thread.join(timeout=30.0)
    finally:
        env.close()
