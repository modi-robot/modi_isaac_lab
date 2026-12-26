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

"""Reach in the fixed CoArm7 Cell."""

from isaaclab.managers import EventTermCfg, SceneEntityCfg, TerminationTermCfg
from isaaclab.utils import configclass

from modi_isaac_lab.tasks.manager_based.coarm7_manipulation.assets.coarm7_cell import (
    CELL_NON_ARM_BODIES,
    CELL_STRUCTURE_COLLIDERS,
    CELL_TABLETOP_COLLIDERS,
    COARM7_CELL_CFG,
    cell_contact_sensor_cfg,
    configure_cell_view,
)
from modi_isaac_lab.tasks.manager_based.coarm7_manipulation.assets.coarm7_pedestal import (
    TCP_SITES,
)
from modi_isaac_lab.tasks.manager_based.coarm7_manipulation.reach.mdp.events import (
    reset_held_joints,
)
from modi_isaac_lab.tasks.manager_based.coarm7_manipulation.reach.reach_setup import (
    reset_offset_cfg,
    tcp_sensor_cfg,
)
from modi_isaac_lab.tasks.manager_based.coarm7_manipulation.training_terms import (
    partner_contact,
)

from ..coarm7_pedestal.joint_pos_env_cfg import CoArm7PedestalReachEnvCfg


@configclass
class CoArm7CellReachEnvCfg(CoArm7PedestalReachEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = COARM7_CELL_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

        # For the contact sensors, as on the Bi robot.
        self.scene.robot.spawn.activate_contact_sensors = True
        self.scene.robot.spawn.articulation_props.enabled_self_collisions = True
        self.scene.env_spacing = 3.0
        self.scene.ee_frame = tcp_sensor_cfg(
            "base_link", {side + "_ee_tcp": TCP_SITES[side] for side in ("left", "right")}
        )
        configure_cell_view(self)
        for side in ["left", "right"]:
            # Smooth the targets: unfiltered exploration noise drives the arms into the enclosure
            # hard enough to destabilize the solver.
            getattr(self.actions, side + "_arm_action").alpha = 0.1
        self.curriculum.action_rate.params["weight"] = -0.005
        self.curriculum.left_joint_vel.params["weight"] = -0.001
        self.curriculum.right_joint_vel.params["weight"] = -0.001
        self.events.reset_robot_joints = reset_offset_cfg(["[LR]_joint[23567]"], -0.2, 0.2)
        self.events.reset_shoulders = None
        self.events.reset_left_shoulder = reset_offset_cfg(["L_joint1"], -0.5, 0.0)
        self.events.reset_right_shoulder = reset_offset_cfg(["R_joint1"], 0.0, 0.5)
        self.events.reset_elbows = reset_offset_cfg(["[LR]_joint4"], 0.0, 0.5)
        self.events.reset_fingers = None
        self.events.reset_held_joints = EventTermCfg(
            func=reset_held_joints,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=["[LR]_4C2_[lr]_[123]_joint"],
                )
            },
        )
        self.scene.cell_contact = cell_contact_sensor_cfg(
            CELL_STRUCTURE_COLLIDERS + CELL_TABLETOP_COLLIDERS + CELL_NON_ARM_BODIES, history_length=self.decimation
        )
        self.terminations.cell_contact = TerminationTermCfg(
            func=partner_contact, params={"threshold": 1.0, "sensor_cfg": SceneEntityCfg("cell_contact")}
        )
        self.scene.body_contact = None
        self.terminations.body_contact = None
        self.rewards.collision.params["term_keys"] = ["cell_contact", "arm_contact"]
