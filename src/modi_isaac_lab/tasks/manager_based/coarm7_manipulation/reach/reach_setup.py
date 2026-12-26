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

"""Settings shared by the four CoArm7 reach tasks ( single arm,  and bimanual,  Cell).

All of them track targets with the gripper's TCP, start from the default pose plus joint offsets, and report how
often every TCP is at its target.
"""

from isaaclab.envs import mdp
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformerCfg, OffsetCfg

from ..site_frames import SiteFrameTransformerCfg
from ..training_terms import SuccessBonus
from .mdp.tcp_commands import (
    TcpPoseCommandCfg,
    tcp_orientation_error,
    tcp_position_error,
    tcp_position_error_tanh,
    tcp_targets_reached,
)

# Rotate the raw TCP axes (+Z approach, +X up at home) into policy axes (+X approach, +Z up).
BIMANUAL_TCP_ROT = SINGLE_TCP_ROT = (0.70710678, 0.0, 0.70710678, 0.0)
TARGET_RPY = (-0.2, 0.2)


def tcp_sensor_cfg(root_body, sites, rot=BIMANUAL_TCP_ROT):
    """Frame transformer on the TCP sites. ``sites`` maps frame names to site paths below the robot prim."""
    return SiteFrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/" + root_body,
        target_frames=[
            FrameTransformerCfg.FrameCfg(
                prim_path="{ENV_REGEX_NS}/Robot/" + site, name=name, offset=OffsetCfg(rot=rot)
            )
            for name, site in sites.items()
        ],
    )


def tcp_command_cfg(body_name, tcp_index, origin_body, origin_offset, pos_x, pos_y, pos_z, visual_prefix=""):
    """TCP pose targets in the origin frame, resampled every 4 s, within TARGET_RPY of the origin axes."""
    cfg = TcpPoseCommandCfg(
        asset_name="robot",
        body_name=body_name,
        tcp_index=tcp_index,
        origin_body_name=origin_body,
        origin_offset=origin_offset,
        resampling_time_range=(4.0, 4.0),
        debug_vis=True,
        ranges=TcpPoseCommandCfg.Ranges(
            pos_x=pos_x, pos_y=pos_y, pos_z=pos_z, roll=TARGET_RPY, pitch=TARGET_RPY, yaw=TARGET_RPY
        ),
    )
    if visual_prefix:
        cfg.goal_pose_visualizer_cfg.prim_path = f"/Visuals/{visual_prefix}/goal"
        cfg.current_pose_visualizer_cfg.prim_path = f"/Visuals/{visual_prefix}/tcp"
    return cfg


def use_tcp_rewards(rewards, prefix, command_name):
    """Point the position, fine-grained position and orientation terms ``<prefix>_...`` at the TCP command."""
    for suffix, func, extra in [
        ("position_tracking", tcp_position_error, {}),
        ("position_tracking_fine_grained", tcp_position_error_tanh, {"std": 0.1}),
        ("orientation_tracking", tcp_orientation_error, {}),
    ]:
        reward = getattr(rewards, prefix + "_" + suffix)
        reward.func = func
        reward.params = {"command_name": command_name, **extra}


def success_cfg(command_names):
    """Plus one per second while every TCP is within 5 cm and 0.2 rad of its target; logs Metrics/success_rate."""
    return RewTerm(
        func=SuccessBonus,
        params={
            "condition": tcp_targets_reached,
            "params": {"command_names": command_names, "position_threshold": 0.05, "orientation_threshold": 0.2},
        },
        weight=1.0,
    )


def reset_offset_cfg(joint_names, low, high):
    """Reset the given joints to their default position plus a uniform offset in [low, high] rad, at rest."""
    return EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=joint_names),
            "position_range": (low, high),
            "velocity_range": (0.0, 0.0),
        },
    )
