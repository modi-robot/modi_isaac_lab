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

from isaaclab.sensors import FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.utils import configclass

from ... import mdp

from ...cabinet_env_cfg import (  # isort: skip
    FRAME_MARKER_SMALL_CFG,
    CabinetEnvCfg,
)


##
# Pre-defined configs
##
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


@configclass
class CoArm7CabinetEnvCfg(CabinetEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # Set CoArm7 as robot
        self.scene.robot = COARM7_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

        # Set Actions for the specific robot type (CoArm7)
        self.actions.arm_action = GravityCompensatedJointPositionActionCfg(
            asset_name="robot",
            joint_names=["L_joint[1-7]"],
            scale=1.0,
            use_default_offset=True,
            alpha=0.1,
        )
        self.actions.gripper_action = mdp.BinaryJointPositionActionCfg(
            asset_name="robot",
            joint_names=["L_4C2_[lr]_[123]_joint"],
            open_command_expr={"L_4C2_[lr]_[123]_joint": 0.0},
            close_command_expr={"L_4C2_[lr]_[123]_joint": 0.85536},
        )

        # Listens to the required transforms
        # IMPORTANT: The order of the frames in the list is important. The first frame is the tool center point (TCP)
        # the other frames are the fingers
        self.scene.ee_frame = SiteFrameTransformerCfg(
            prim_path="{ENV_REGEX_NS}/Robot/base_link",
            visualizer_cfg=FRAME_MARKER_SMALL_CFG.replace(prim_path="/Visuals/EndEffectorFrameTransformer"),
            debug_vis=False,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/" + TCP_SITE,
                    name="ee_tcp",
                ),
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/L_4C2_l_3",
                    name="tool_leftfinger",
                    offset=OffsetCfg(pos=(0.0285, 0.0, 0.009)),
                ),
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/L_4C2_r_3",
                    name="tool_rightfinger",
                    offset=OffsetCfg(pos=(0.0285, 0.0, 0.009)),
                ),
            ],
        )

        # override rewards
        self.rewards.align_ee_handle.params = {"approach_axis": 2, "up_axis_sign": -1.0}
        self.rewards.approach_gripper_handle.params["offset"] = 0.0529
        self.rewards.grasp_handle.params["open_joint_pos"] = 0.0
        self.rewards.grasp_handle.params["asset_cfg"].joint_names = ["L_4C2_[lr]_[123]_joint"]

    def play_mode(self):
        super().play_mode()
        self.scene.env_spacing = 2.5
