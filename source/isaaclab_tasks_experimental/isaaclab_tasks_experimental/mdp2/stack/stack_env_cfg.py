# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Stack: put three cubes on a table on top of each other with a parallel gripper.

The MDP2 counterpart of :mod:`isaaclab_tasks.contrib.stack.stack_env_cfg`, with its table, cubes, time step and
physics settings. The robots share :class:`StackSceneCfg` and :class:`StackEnvCfg`.
"""

from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnvCfg
from isaaclab_experimental.mdp2 import MISSING
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg, NewtonShapeCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_ov.sim.schemas import PhysxRigidBodyCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

from isaaclab_tasks.utils import PresetCfg

CUBE_PROPERTIES = [
    PhysxRigidBodyCfg(
        solver_position_iteration_count=16,
        solver_velocity_iteration_count=1,
        max_angular_velocity=1000.0,
        max_linear_velocity=1000.0,
        max_depenetration_velocity=5.0,
        disable_gravity=False,
    )
]


CUBE_SIZE = 0.0468
"""Edge of a stacking cube [m]."""


def cube(name: str, color: tuple[float, float, float], position: tuple[float, float, float]) -> RigidObjectCfg:
    """Return one of the stacking cubes, which rests on the table at ``position``."""
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        init_state=RigidObjectCfg.InitialStateCfg(pos=position),
        # A primitive, not MDP1's ``Props/Blocks`` asset: Newton fits that asset's ``boundingCube`` collider to the
        # axes of its mesh, which are not the block's, and gets a box up to 16 mm wider than the block.
        spawn=sim_utils.CuboidCfg(
            size=(CUBE_SIZE, CUBE_SIZE, CUBE_SIZE),
            rigid_props=CUBE_PROPERTIES,
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            mass_props=sim_utils.MassCfg(mass=0.02),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
        ),
    )


@configclass
class StackSceneCfg(InteractiveSceneCfg):
    robot: ArticulationCfg = MISSING
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.5, 0.0, 0.0), rot=(0.0, 0.0, 0.707, 0.707)),
        spawn=sim_utils.UsdFileCfg(usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Mounts/SeattleLabTable/table_instanceable.usd"),
    )
    plane = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -1.05)),
        spawn=sim_utils.GroundPlaneCfg(),
    )
    light = AssetBaseCfg(
        prim_path="/World/light", spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0)
    )
    cube_1: RigidObjectCfg = cube("Cube_1", (0.0, 0.0, 0.8), (0.4, 0.0, 0.0203))
    cube_2: RigidObjectCfg = cube("Cube_2", (0.8, 0.0, 0.0), (0.55, 0.05, 0.0203))
    cube_3: RigidObjectCfg = cube("Cube_3", (0.0, 0.6, 0.0), (0.6, -0.1, 0.0203))


@configclass
class StackPhysicsCfg(PresetCfg):
    ovphysx: OvPhysxCfg = OvPhysxCfg(
        friction_offset_threshold=0.04,
        bounce_threshold_velocity=0.01,
        gpu_found_lost_aggregate_pairs_capacity=1024 * 1024 * 4,
        gpu_total_aggregate_pairs_capacity=2**21,
        friction_correlation_distance=0.00625,
        solve_articulation_contact_last=True,
    )
    newton_mjwarp: NewtonCfg = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            solver="newton",
            integrator="implicitfast",
            njmax=300,
            nconmax=200,
            impratio=10.0,
            cone="elliptic",
            iterations=100,
            ls_iterations=15,
            use_mujoco_contacts=False,
            ccd_iterations=35,
        ),
        collision_cfg=NewtonCollisionPipelineCfg(),
        default_shape_cfg=NewtonShapeCfg(),
        num_substeps=2,
    )
    default: NewtonCfg = newton_mjwarp


@configclass
class StackEnvCfg(MDP2RLEnvCfg):
    sim: SimulationCfg = SimulationCfg(dt=0.01, render_interval=2, physics=StackPhysicsCfg())
    decimation: int = 5
    scene: StackSceneCfg = MISSING
    task: mdp2.TaskCfg = MISSING
