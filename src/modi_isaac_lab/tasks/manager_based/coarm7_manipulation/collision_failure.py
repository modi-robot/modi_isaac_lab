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

"""Ignore internal 4C2 linkage contacts when classifying task failures.
Physical collision response, contacts with other links and cross-arm contacts stay enabled.
"""

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import ContactSensorCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg

from .assets.coarm7_cell import (
    CELL_NON_ARM_BODIES,
    CELL_STRUCTURE_COLLIDERS,
    cell_contact_sensor_cfg,
)
from .assets.coarm7_pedestal import ARM_BODY_NAMES, NON_ARM_BODIES
from .training_terms import partner_contacts, terminated_by

SIDES = ("left", "right")
FINGERS = ("4C2_l_3", "4C2_r_3")
# Any contact force counts. The sensors report only contacts with their filter partners, and the robot's excluded
# pairs report none, so a bare touch is enough.
CONTACT_THRESHOLD = 0.0


def self_contact_sensor_cfgs(history_length, other_bodies, robot_path="{ENV_REGEX_NS}/Robot"):
    """Ignore internal 4C2 linkage contacts when classifying task failures.
    Physical collision response, contacts with other links and cross-arm contacts stay enabled.
    """
    arm = {side: [f"{side[0].upper()}_{name}" for name in ARM_BODY_NAMES] for side in SIDES}
    robot_bodies = arm["left"] + arm["right"] + list(other_bodies)

    def sensor(bodies, partners):
        return ContactSensorCfg(
            prim_path=robot_path + "/(" + "|".join(bodies) + ")",
            filter_prim_paths_expr=[robot_path + "/" + partner for partner in partners],
            history_length=history_length,
        )

    links = [body for side in SIDES for body in arm[side] if "_4C2_" not in body]
    sensors = {"arm_self_contact": sensor(links, robot_bodies)}
    for side in SIDES:
        fingers = [body for body in arm[side] if "_4C2_" in body]
        sensors[f"{side}_finger_self_contact"] = sensor(fingers, [b for b in robot_bodies if b not in fingers])
    return sensors


def use_collision_failure(cfg, cell=False):
    """Ignore internal 4C2 linkage contacts when classifying task failures.
    Physical collision response, contacts with other links and cross-arm contacts stay enabled.
    """
    robot = cfg.scene.robot.spawn
    robot.activate_contact_sensors = True
    if cell:
        # Keep the solver settings the Cell asset states; this property also reaches Newton.
        robot.articulation_props.enabled_self_collisions = True
    else:
        robot.articulation_props = [
            PhysxArticulationCfg(enabled_self_collisions=True),
            NewtonArticulationCfg(self_collision_enabled=True),
        ]
    sensors = self_contact_sensor_cfgs(cfg.decimation, CELL_NON_ARM_BODIES if cell else NON_ARM_BODIES)
    for name, sensor in sensors.items():
        setattr(cfg.scene, name, sensor)
    cfg.terminations.self_contact = DoneTerm(
        func=partner_contacts, params={"threshold": CONTACT_THRESHOLD, "sensor_names": list(sensors)}
    )
    term_keys = ["self_contact"]
    if cell:
        cfg.scene.cell_contact = cell_contact_sensor_cfg(CELL_STRUCTURE_COLLIDERS, history_length=cfg.decimation)
        cfg.terminations.cell_contact = DoneTerm(
            func=partner_contacts, params={"threshold": CONTACT_THRESHOLD, "sensor_names": ["cell_contact"]}
        )
        term_keys.append("cell_contact")
    # A crash that ends the episode both ways counts once.
    cfg.rewards.collision = RewTerm(
        func=terminated_by, params={"term_keys": term_keys}, weight=-10.0 / (cfg.sim.dt * cfg.decimation)
    )
