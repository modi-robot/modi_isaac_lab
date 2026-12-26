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

"""Cube lifting with either hand in the Cell."""

from isaaclab.utils import configclass

from modi_isaac_lab.tasks.manager_based.coarm7_manipulation.assets.coarm7_cell import (
    CELL_AGGREGATE_PAIRS_CAPACITY,
    COARM7_CELL_CFG,
    configure_cell_view,
)
from modi_isaac_lab.tasks.manager_based.coarm7_manipulation.collision_failure import (
    use_collision_failure,
)
from modi_isaac_lab.tasks.manager_based.coarm7_manipulation.tabletop import (
    CELL_ARM_X,
    CELL_TABLE_TOP,
)

from ..coarm7_pedestal.joint_pos_env_cfg import configure_left_arm, use_either_hand
from ..coarm7_single.joint_pos_env_cfg import CoArm7CubeLiftEnvCfg


@configclass
class CoArm7CellCubeLiftEnvCfg(CoArm7CubeLiftEnvCfg):
    """The Cell with the cube on its own tabletop and a fixed pedestal, lifting with either
    hand."""

    def __post_init__(self):
        super().__post_init__()
        configure_left_arm(self, COARM7_CELL_CFG, "base_link", arm_x=CELL_ARM_X, table_top=CELL_TABLE_TOP)
        use_either_hand(self)

        use_collision_failure(self, cell=True)
        self.scene.table = None
        self.scene.plane.init_state.pos = (0.0, 0.0, 0.0)
        self.scene.env_spacing = 3.0
        for physx in (self.sim.physics.isaacsim_physx, self.sim.physics.default):
            physx.gpu_total_aggregate_pairs_capacity = CELL_AGGREGATE_PAIRS_CAPACITY
        configure_cell_view(self)
