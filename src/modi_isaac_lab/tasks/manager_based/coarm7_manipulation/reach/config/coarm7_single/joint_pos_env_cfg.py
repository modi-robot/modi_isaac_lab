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

"""Single-arm Reach: the TCP tracks pose targets in the frame of the arm's base."""

from isaaclab.utils import configclass

from modi_isaac_lab.tasks.manager_based.coarm7_manipulation.assets.coarm7_single import (
    COARM7_CFG,
    TCP_SITE,
)
from modi_isaac_lab.tasks.manager_based.coarm7_manipulation.joint_actions import (
    GravityCompensatedJointPositionActionCfg,
)
from modi_isaac_lab.tasks.manager_based.coarm7_manipulation.reach.reach_setup import (
    SINGLE_TCP_ROT,
    success_cfg,
    tcp_command_cfg,
    tcp_sensor_cfg,
    use_tcp_rewards,
)
from modi_isaac_lab.tasks.manager_based.coarm7_manipulation.training_terms import (
    use_joint_speed_limits,
)

from ...reach_env_cfg import ReachEnvCfg


@configclass
class CoArm7ReachEnvCfg(ReachEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        self.scene.robot = COARM7_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

        # Targets in the frame of the arm's base, in front of the TCP's start position (0.41 m ahead, 0.34 m up),
        # as in the bimanual tasks.
        self.scene.ee_frame = tcp_sensor_cfg("base_link", {"ee_tcp": TCP_SITE}, SINGLE_TCP_ROT)
        self.commands.ee_pose = tcp_command_cfg(
            body_name="L_4C2_base_link",
            tcp_index=0,
            origin_body="base_link",
            origin_offset=(0.0, 0.0, 0.0),
            pos_x=(0.31, 0.51),
            pos_y=(0.10, 0.35),
            pos_z=(0.66, 0.88),
        )
        use_tcp_rewards(self.rewards, "end_effector", "ee_pose")

        self.actions.arm_action = GravityCompensatedJointPositionActionCfg(
            asset_name="robot",
            joint_names=[f"L_joint{i}" for i in range(1, 8)],
            scale=0.5,
            use_default_offset=True,
        )

        self.rewards.success = success_cfg(["ee_pose"])
        use_joint_speed_limits(self, ["L_joint[1-7]"])
