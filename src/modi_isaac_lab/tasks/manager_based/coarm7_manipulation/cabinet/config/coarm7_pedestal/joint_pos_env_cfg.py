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

"""Drawer opening with the left arm of the pedestal robot."""

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformerCfg, OffsetCfg
from isaaclab.utils import configclass
from isaaclab_physx.sim.schemas import PhysxArticulationCfg

from modi_isaac_lab.tasks.manager_based.coarm7_manipulation.assets.coarm7_pedestal import (
    COARM7_PEDESTAL_CFG,
    FINGER_OPEN,
    TCP_SITES,
)
from modi_isaac_lab.tasks.manager_based.coarm7_manipulation.joint_actions import (
    GravityCompensatedJointPositionActionCfg,
)
from modi_isaac_lab.tasks.manager_based.coarm7_manipulation.site_frames import (
    SiteFrameTransformerCfg,
)
from modi_isaac_lab.tasks.manager_based.coarm7_manipulation.training_terms import (
    use_joint_speed_limits,
)

from ... import mdp
from ...cabinet_env_cfg import FRAME_MARKER_SMALL_CFG
from ..coarm7_single.joint_pos_env_cfg import CoArm7CabinetEnvCfg

# The left arm works; the right arm hangs beside the pedestal.
ARM_JOINTS = "L_joint[1-7]"
FINGER_JOINTS = "L_4C2_[lr]_[123]_joint"
FINGER_DRIVE_JOINT = "L_4C2_[lr]_[123]_joint"
# Distance from the gripper centerline to an open fingertip.
OPEN_FINGERTIP_OFFSET = 0.0529


@configclass
class CoArm7PedestalCabinetEnvCfg(CoArm7CabinetEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = COARM7_PEDESTAL_CFG.copy()
        self.scene.robot.prim_path = "{ENV_REGEX_NS}/Robot"
        self.scene.robot.spawn.articulation_props = [PhysxArticulationCfg(enabled_self_collisions=True)]
        # Put the handle in front of the left shoulder.
        self.scene.cabinet.init_state.pos = (0.72, 0.22, 0.68)

        self.actions.arm_action = GravityCompensatedJointPositionActionCfg(
            asset_name="robot",
            joint_names=[ARM_JOINTS],
            scale=1.0,
            use_default_offset=True,
            alpha=0.1,
        )
        self.actions.gripper_action = mdp.BinaryJointPositionActionCfg(
            asset_name="robot",
            joint_names=[FINGER_DRIVE_JOINT],
            open_command_expr={FINGER_DRIVE_JOINT: FINGER_OPEN["left"]},
            close_command_expr={FINGER_DRIVE_JOINT: 0.85536},
        )

        for term in [self.observations.policy.joint_pos, self.observations.policy.joint_vel]:
            term.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=[ARM_JOINTS, FINGER_JOINTS])
        self.events.reset_robot_joints.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=[ARM_JOINTS])
        self.terminations.unstable_physics.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=[ARM_JOINTS])
        self.rewards.joint_pos_limits.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=[ARM_JOINTS])
        use_joint_speed_limits(self, [ARM_JOINTS])
        # No action drives the right arm, so reset also restores its position targets.
        self.events.reset_all.params = {"reset_joint_targets": True}

        self.scene.ee_frame = SiteFrameTransformerCfg(
            prim_path="{ENV_REGEX_NS}/Robot/base_link",
            visualizer_cfg=FRAME_MARKER_SMALL_CFG.replace(prim_path="/Visuals/EndEffectorFrameTransformer"),
            debug_vis=False,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/" + TCP_SITES["left"],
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

        self.rewards.align_ee_handle.params = {"approach_axis": 2, "up_axis_sign": -1.0}
        self.rewards.approach_gripper_handle.params["offset"] = OPEN_FINGERTIP_OFFSET
        self.rewards.grasp_handle.params["open_joint_pos"] = FINGER_OPEN["left"]
        self.rewards.grasp_handle.params["asset_cfg"].joint_names = [FINGER_JOINTS]
