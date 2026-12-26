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

"""Physics choices shared by the CoArm7 manager-based tasks."""

from isaaclab.utils import configclass
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_physx.physics import PhysxCfg
from isaaclab_tasks.utils import PresetCfg


def newton_mjwarp_cfg(num_substeps=2, nconmax=None, njmax=300):
    """Newton with the MuJoCo Warp solver settings of the CoArm7 assets, split into ``num_substeps`` substeps.

    ``nconmax`` and ``njmax`` size the contact and constraint buffers per environment; Isaac Lab sizes the contact
    buffer itself by default (None) and gives 300 constraint rows.
    """
    return NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            integrator="implicitfast", cone="elliptic", impratio=10.0, nconmax=nconmax, njmax=njmax
        ),
        num_substeps=num_substeps,
    )


MANIPULATION_NCONMAX = 128
MANIPULATION_NJMAX = 6 * MANIPULATION_NCONMAX


def manipulation_newton_mjwarp_cfg(num_substeps=2):
    """:func:`newton_mjwarp_cfg` with the buffers of the tasks that handle objects."""
    return newton_mjwarp_cfg(num_substeps, nconmax=MANIPULATION_NCONMAX, njmax=MANIPULATION_NJMAX)


@configclass
class CoArm7PhysicsCfg(PresetCfg):
    isaacsim_physx: PhysxCfg = PhysxCfg()
    newton_mjwarp: NewtonCfg = newton_mjwarp_cfg(num_substeps=2)
    default: PhysxCfg = isaacsim_physx
