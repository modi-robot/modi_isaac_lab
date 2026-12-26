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

"""Bimanual Reach: the task on the pedestal robot."""

from isaaclab.utils import configclass
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg

from modi_isaac_lab.tasks.manager_based.coarm7_manipulation.assets.coarm7_pedestal import (
    ARM_BODY_NAMES,
    COARM7_PEDESTAL_CFG,
    NON_ARM_BODIES,
    TCP_SITES,
)

from ..coarm7_bimanual.joint_pos_env_cfg import (
    CoArm7ReachEnvCfg,
    set_collision_failure,
    set_tcp_targets,
)


@configclass
class CoArm7PedestalReachEnvCfg(CoArm7ReachEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = COARM7_PEDESTAL_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        # Arm-to-arm and arm-to-torso contact can end a reach episode on either backend.
        self.scene.robot.spawn.articulation_props = [
            PhysxArticulationCfg(enabled_self_collisions=True),
            NewtonArticulationCfg(self_collision_enabled=True),
        ]
        set_tcp_targets(self, TCP_SITES, (0.70710678, 0.0, 0.70710678, 0.0), "base_link", pos_x=(0.25, 0.45))
        set_collision_failure(self, ARM_BODY_NAMES, NON_ARM_BODIES)
