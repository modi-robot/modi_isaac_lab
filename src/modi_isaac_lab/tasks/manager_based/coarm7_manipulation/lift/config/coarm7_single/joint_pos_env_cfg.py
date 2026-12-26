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


import math

from isaaclab.assets import RigidObjectCfg
from isaaclab.sensors import FrameTransformerCfg
from isaaclab.utils import configclass

from ... import mdp
from ...lift_env_cfg import (
    LiftEnvCfg,
)

##
# Pre-defined configs
##
from isaaclab.markers.config import FRAME_MARKER_CFG  # isort: skip
from isaaclab import sim

from modi_isaac_lab.tasks.manager_based.coarm7_manipulation.assets.coarm7_single import (
    COARM7_CFG,
    TCP_SITE,
)
from modi_isaac_lab.tasks.manager_based.coarm7_manipulation.joint_actions import (
    GravityCompensatedJointPositionActionCfg,
)
from modi_isaac_lab.tasks.manager_based.coarm7_manipulation.site_frames import (
    SiteFrameTransformerCfg,
)

from ....tabletop import CHEST_POSE, TABLE_CFG, TABLE_TOP

READY_POSE = {n: v for n, v in CHEST_POSE.items() if n.startswith("L_")}


@configclass
class CoArm7CubeLiftEnvCfg(LiftEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # Set CoArm7 as robot
        self.scene.robot = COARM7_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.robot.init_state.joint_pos.update(READY_POSE)
        self.actions.arm_action = GravityCompensatedJointPositionActionCfg(
            asset_name="robot",
            joint_names=["L_joint[1-7]"],
            scale=0.035,
            incremental=True,
        )

        self.actions.gripper_action = mdp.BinaryJointPositionActionCfg(
            asset_name="robot",
            joint_names=["L_4C2_[lr]_[123]_joint"],
            open_command_expr={"L_4C2_[lr]_[123]_joint": 0.0},
            close_command_expr={"L_4C2_[lr]_[123]_joint": 0.85536},
        )

        # Set the body name for the end effector
        self.commands.object_pose.body_name = "L_4C2_base_link"
        self.commands.object_pose.ranges.pitch = (math.pi / 2, math.pi / 2)

        # Set Cube as object
        self.scene.table = TABLE_CFG.copy()
        self.scene.plane.init_state.pos = (0.0, 0.0, 0.0)
        self.scene.object = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Object",
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.36, 0.21, TABLE_TOP + 0.03)),
            spawn=sim.CuboidCfg(
                size=(0.048,) * 3,
                rigid_props=sim.RigidBodyPropertiesCfg(),
                mass_props=sim.MassPropertiesCfg(mass=0.06),
                collision_props=sim.CollisionPropertiesCfg(),
                visual_material=sim.PreviewSurfaceCfg(diffuse_color=(0.85, 0.13, 0.04)),
            ),
        )
        self.events.reset_object_position.params["pose_range"]["y"] = (-0.12, 0.12)
        self.commands.object_pose.ranges.pos_z = (TABLE_TOP + 0.12, TABLE_TOP + 0.3)
        self.commands.object_pose.ranges.pos_y = (0.08, 0.34)
        for term in vars(self.rewards).values():
            if term is not None:
                for params in (term.params, term.params.get("params", {})):
                    if "minimal_height" in params:
                        params["minimal_height"] = TABLE_TOP + 0.06
        self.terminations.object_dropping.params["minimum_height"] = TABLE_TOP - 0.05
        marker_cfg = FRAME_MARKER_CFG.copy()
        marker_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
        marker_cfg.prim_path = "/Visuals/FrameTransformer"
        self.scene.ee_frame = SiteFrameTransformerCfg(
            prim_path="{ENV_REGEX_NS}/Robot/base_link",
            debug_vis=False,
            visualizer_cfg=marker_cfg,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/" + TCP_SITE,
                    name="end_effector",
                ),
            ],
        )
