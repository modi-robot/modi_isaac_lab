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

"""Cube lifting with either hand on the pedestal robot, and the setup that the Cell task shares."""

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformerCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg

from modi_isaac_lab.tasks.manager_based.coarm7_manipulation.assets.coarm7_pedestal import (
    COARM7_PEDESTAL_CFG,
    TCP_SITES,
)
from modi_isaac_lab.tasks.manager_based.coarm7_manipulation.collision_failure import (
    use_collision_failure,
)
from modi_isaac_lab.tasks.manager_based.coarm7_manipulation.joint_actions import (
    GravityCompensatedJointPositionActionCfg,
)
from modi_isaac_lab.tasks.manager_based.coarm7_manipulation.site_frames import (
    SiteFrameTransformerCfg,
)
from modi_isaac_lab.tasks.manager_based.coarm7_manipulation.tabletop import (
    ARM_JOINTS as BOTH_ARMS,
)
from modi_isaac_lab.tasks.manager_based.coarm7_manipulation.tabletop import (
    TABLE_CFG,
    TABLE_TOP,
    gripper_action_cfg,
)
from modi_isaac_lab.tasks.manager_based.coarm7_manipulation.training_terms import (
    joint_band_penalty,
    use_joint_speed_limits,
)

from ... import mdp
from ..coarm7_single.joint_pos_env_cfg import CoArm7CubeLiftEnvCfg

# The left arm, which configure_left_arm sets up; use_either_hand adds the right arm.
ARM_JOINTS = "L_joint[1-7]"
FINGER_JOINTS = "L_4C2_[lr]_[123]_joint"
EE_BODY = "L_4C2_base_link"
# Hover above the cube with the gripper pointing forward and about 20 degrees down, clear of the wrist limit.
from ....tabletop import CHEST_POSE as READY_POSE

CUBE_HALF_SIZE = 0.024


def configure_left_arm(cfg, robot_cfg, root_body, arm_x, table_top):
    """Replace the arm of a lift configuration with the left arm of a robot.

    ``arm_x`` is the X position of the arm bases and ``table_top`` the tabletop height,
    both in the robot root frame.
    """
    table_top_w = robot_cfg.init_state.pos[2] + table_top

    cfg.scene.robot = robot_cfg.copy()
    cfg.scene.robot.prim_path = "{ENV_REGEX_NS}/Robot"
    cfg.scene.robot.init_state.joint_pos.update(READY_POSE)
    cfg.scene.ee_frame = SiteFrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/" + root_body,
        debug_vis=False,
        target_frames=[
            FrameTransformerCfg.FrameCfg(
                prim_path="{ENV_REGEX_NS}/Robot/" + TCP_SITES["left"],
                name="end_effector",
            ),
        ],
    )

    cfg.events.reset_all.params = {"reset_joint_targets": True}

    cfg.scene.object.init_state.pos = (arm_x + 0.36, 0.15, table_top_w + CUBE_HALF_SIZE + 0.006)
    cfg.events.reset_object_position.params["pose_range"] = {
        "x": (-0.06, 0.06),
        "y": (-0.10, 0.10),
        "z": (0.0, 0.0),
    }

    cfg.terminations.abnormal_robot.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=[ARM_JOINTS])

    cfg.actions.arm_action = GravityCompensatedJointPositionActionCfg(
        asset_name="robot",
        joint_names=[ARM_JOINTS],
        scale=0.035,
        incremental=True,
    )
    cfg.actions.gripper_action = gripper_action_cfg("left")

    for term in [cfg.observations.policy.joint_pos, cfg.observations.policy.joint_vel, cfg.rewards.joint_vel]:
        term.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=[ARM_JOINTS, FINGER_JOINTS])

    # Goals are sampled in the robot root frame, 0.12 m to 0.30 m above the table.
    cfg.commands.object_pose.body_name = EE_BODY
    cfg.commands.object_pose.ranges.pos_x = (arm_x + 0.28, arm_x + 0.42)
    cfg.commands.object_pose.ranges.pos_y = (0.0, 0.3)
    cfg.commands.object_pose.ranges.pos_z = (table_top + 0.12, table_top + 0.30)
    cfg.commands.object_pose.ranges.pitch = (0.0, 0.0)

    lifted = {"minimal_height": table_top_w + CUBE_HALF_SIZE + 0.016}
    rewards = cfg.rewards
    for term in [rewards.lifting_object, rewards.object_goal_tracking, rewards.object_goal_tracking_fine_grained]:
        term.params.update(lifted)
    cfg.rewards.success.params["params"].update(lifted)
    cfg.terminations.object_dropping.params["minimum_height"] = table_top_w - 0.05


def use_either_hand(cfg):
    """Let a lift configuration set up by :func:`configure_left_arm` lift the cube with either hand.

    Both arms and grippers are driven. The cube starts on either side of the robot's midplane and its goal lies on
    the same side; the reaching and holding terms take the gripper closer to the cube, so the policy picks the hand.
    The right arm mirrors the left one: its hover pose, start offsets and gripper. The caller adds the collision
    failure with :func:`use_collision_failure`.
    """

    cfg.scene.ee_frame.target_frames.append(
        FrameTransformerCfg.FrameCfg(prim_path="{ENV_REGEX_NS}/Robot/" + TCP_SITES["right"], name="right_end_effector")
    )
    cfg.actions.right_arm_action = cfg.actions.arm_action.replace(joint_names=["R_joint[1-7]"])
    cfg.actions.right_gripper_action = gripper_action_cfg("right")
    both = [BOTH_ARMS, "[LR]_4C2_[lr]_[123]_joint"]
    for term in [cfg.observations.policy.joint_pos, cfg.observations.policy.joint_vel, cfg.rewards.joint_vel]:
        term.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=both)
    cfg.terminations.abnormal_robot.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=[BOTH_ARMS])
    cfg.events.reset_robot_joints.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=[BOTH_ARMS])
    # The cube starts anywhere between the two hands' sides; the goal keeps the sampled distance from the midplane
    # on the cube's side.
    cfg.scene.object.init_state.pos = (cfg.scene.object.init_state.pos[0], 0.0, cfg.scene.object.init_state.pos[2])
    cfg.events.reset_object_position.params["pose_range"]["y"] = (-0.25, 0.25)
    command = cfg.commands.object_pose
    cfg.commands.object_pose = mdp.SameSideUniformPoseCommandCfg(
        **{k: getattr(command, k) for k in command.__dataclass_fields__ if k != "class_type"}
    )
    use_joint_speed_limits(cfg, [BOTH_ARMS])
    cfg.rewards.joint_pos_limits = joint_band_penalty([BOTH_ARMS])


@configclass
class CoArm7PedestalCubeLiftEnvCfg(CoArm7CubeLiftEnvCfg):
    """The pedestal robot in front of a table at the height of the Cell tabletop, lifting with either hand."""

    def __post_init__(self):
        super().__post_init__()
        configure_left_arm(self, COARM7_PEDESTAL_CFG, "base_link", arm_x=0.0, table_top=TABLE_TOP)
        use_either_hand(self)
        use_collision_failure(self)
        self.scene.plane.init_state.pos = (0.0, 0.0, 0.0)
        self.scene.table = TABLE_CFG.copy()
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(1.6, 1.4, 1.3), lookat=(0.3, 0.1, 0.45))
