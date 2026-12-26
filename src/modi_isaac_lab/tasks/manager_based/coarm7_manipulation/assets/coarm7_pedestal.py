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

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg

from ..asset_paths import MANIFEST, asset_usd_path

FINGER_OPEN = {"left": 0.0, "right": 0.0}
TCP_SITES = {side: f"{c}_4C2_base_link/{c}_4C2_ee_link_4" for side, c in zip(("left", "right"), "LR")}
ARM_BODY_NAMES = [n[2:] for n, p in MANIFEST["frame_paths"].items() if n.startswith("L_") and p.count("/") == 2]
NON_ARM_BODIES = ["base_link"]


def arms_partner_contact_sensor_cfg(partners, history_length, robot_path="{ENV_REGEX_NS}/Robot"):
    """Contact sensor on every body of both arms that reports only the contacts with ``partners``.

    ``partners`` are paths relative to the robot prim, each one body or one collider. The sensor keeps the forces of
    the last ``history_length`` physics steps. The robot needs ``spawn.activate_contact_sensors``.
    """
    return ContactSensorCfg(
        prim_path=robot_path + "/[LR]_.*",
        filter_prim_paths_expr=[robot_path + "/" + partner for partner in partners],
        history_length=history_length,
    )


def arm_contact_sensor_cfg(history_length, robot_path="{ENV_REGEX_NS}/Robot", arm_bodies=ARM_BODY_NAMES):
    """Contact sensor on every body of the left arm that reports only the contacts with the right arm.

    The filter lists all right-arm bodies individually. Enable contact sensors on spawn.
    """
    return ContactSensorCfg(
        prim_path=robot_path + "/L_(" + "|".join(arm_bodies) + ")",
        filter_prim_paths_expr=[f"{robot_path}/R_{name}" for name in arm_bodies],
        history_length=history_length,
    )


def robot_cfg(layout):
    home = {n: v for n, v in MANIFEST["initial_positions"].items() if layout != "single" or n.startswith("L_")}
    return ArticulationCfg(
        spawn=sim_utils.UsdFileCfg(
            usd_path=asset_usd_path(layout), rigid_props=PhysxRigidBodyCfg(max_depenetration_velocity=5.0)
        ),
        init_state=ArticulationCfg.InitialStateCfg(joint_pos=home),
        actuators={
            key: ImplicitActuatorCfg(joint_names_expr=[pattern], stiffness=None, damping=None)
            for key, pattern in (("arms", "[LR]_joint[1-7]"), ("grippers", "[LR]_4C2_[lr]_[123]_joint"))
        },
        soft_joint_pos_limit_factor=1.0,
    )


COARM7_PEDESTAL_CFG = robot_cfg("pedestal")
