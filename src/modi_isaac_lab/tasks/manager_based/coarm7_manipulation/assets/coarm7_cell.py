# Modified by MODI for CoArm7. See NOTICE.
# Copyright 2025 Enactic, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Cell static enclosure and a fixed pedestal with shared arms."""

from isaaclab.managers import EventTermCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import UsdFileCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg
from isaaclab_physx.sim.schemas import PhysxArticulationRootPropertiesCfg
from isaaclab_tasks.utils import preset

from ..asset_paths import CELL_WALL_COLLIDERS, asset_usd_path
from ..cell_front_view import CELL_FRONT_EYE, CELL_FRONT_TARGET, show_cell_front
from .coarm7_pedestal import COARM7_PEDESTAL_CFG, arms_partner_contact_sensor_cfg

CELL_AGGREGATE_PAIRS_CAPACITY = 2**21
CELL_STRUCTURE_COLLIDERS = list(CELL_WALL_COLLIDERS.values()) + [f"station/post{i}" for i in range(4, 8)]
CELL_TABLETOP_COLLIDERS = ["station/table"]
CELL_NON_ARM_BODIES = ["base_link"]


def cell_contact_sensor_cfg(partners, history_length, robot_path="{ENV_REGEX_NS}/Robot", prim_path=None):
    """Contact sensor on every body of both arms, or on the bodies of ``prim_path``, that reports only the contacts
    with ``partners``.

    ``partners`` are paths relative to the robot prim, from the lists above; each task picks its own. The sensor
    keeps the forces of the last ``history_length`` physics steps, so that a contact during any physics step of
    an environment step counts. The robot needs ``spawn.activate_contact_sensors``.

    The filter depends on the physics backend. PhysX takes each partner, a collider or a body, as one prim. Newton's
    prim filter matches only rigid bodies, not the static Cell colliders, so on Newton the partners are matched as
    collision shapes: a collider path selects its own shape, a body path the shapes below it.
    """
    physx = arms_partner_contact_sensor_cfg(partners, history_length, robot_path)
    if prim_path is not None:
        physx.prim_path = prim_path
    newton = ContactSensorCfg(
        prim_path=physx.prim_path,
        filter_shape_prim_expr=[robot_path + "/" + partner + "(/.*)?" for partner in partners],
        history_length=history_length,
    )
    return preset(default=physx, isaacsim_physx=physx, newton_mjwarp=newton)


@configclass
class CellUsdCfg(UsdFileCfg):
    """Optional front view for the fixed workstation."""

    hide_walls_from_camera: bool = False
    """Select the front cutaway in the Kit viewport. Mounted cameras keep the physical enclosure."""


COARM7_CELL_CFG = COARM7_PEDESTAL_CFG.copy()
COARM7_CELL_CFG.spawn = CellUsdCfg(usd_path=asset_usd_path("cell"), rigid_props=COARM7_PEDESTAL_CFG.spawn.rigid_props)
# The solver iteration counts authored in the asset, stated here so that a task or the command line can raise them.
COARM7_CELL_CFG.spawn.articulation_props = PhysxArticulationRootPropertiesCfg(
    solver_position_iteration_count=32, solver_velocity_iteration_count=1
)


def _select_cell_front_view(env, env_ids):
    if not env.cfg.scene.robot.spawn.hide_walls_from_camera or "kit" not in env.sim.resolve_visualizer_types():
        return
    from omni.kit.viewport.utility import get_active_viewport

    viewport = get_active_viewport()
    if viewport is not None:
        index = env.cfg.sim.default_visualizer_cfg.origin_env_index
        robot = env.sim.stage.GetPrimAtPath(env.scene.env_prim_paths[index] + "/Robot")
        show_cell_front(viewport, robot)


def cell_view_cfg(front=False):
    """Kit spectator presets relative to the selected environment."""
    eye, lookat = (CELL_FRONT_EYE, CELL_FRONT_TARGET) if front else ((-1.1, 0.7, 1.9), (0.4, 0.0, 1.2))
    try:
        from isaaclab_visualizers.kit import KitVisualizerCfg
    except ImportError:
        return VisualizerCfg(eye=eye, lookat=lookat)
    return KitVisualizerCfg(eye=eye, lookat=lookat, origin_type="env")


def configure_cell_view(cfg):
    """Keep the default rear camera and optionally select the front cutaway after the scene starts."""
    cfg.sim.default_visualizer_cfg = cell_view_cfg()
    cfg.events.cell_front_view = EventTermCfg(func=_select_cell_front_view, mode="startup")
