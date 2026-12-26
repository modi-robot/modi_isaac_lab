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

DT = 1 / 120
STEPS = 480
ASSETS = ("single", "bimanual", "pedestal", "cell")


def simulation_cfg(backend, device, render_interval):
    from isaaclab import sim
    from isaaclab_physx.physics import PhysxCfg

    from modi_isaac_lab.tasks.manager_based.coarm7_manipulation.physics import (
        manipulation_newton_mjwarp_cfg,
    )

    physics = PhysxCfg() if backend == "physx" else manipulation_newton_mjwarp_cfg()
    return sim.SimulationCfg(dt=DT, device=device, render_interval=render_interval, physics=physics)


def create_scene(asset):
    from isaaclab.scene import InteractiveScene

    from modi_isaac_lab.tasks.manager_based.coarm7_manipulation.assets.coarm7_bimanual import (
        COARM7_CFG as COARM7_BIMANUAL_CFG,
    )
    from modi_isaac_lab.tasks.manager_based.coarm7_manipulation.assets.coarm7_cell import (
        COARM7_CELL_CFG,
    )
    from modi_isaac_lab.tasks.manager_based.coarm7_manipulation.assets.coarm7_pedestal import (
        COARM7_PEDESTAL_CFG,
    )
    from modi_isaac_lab.tasks.manager_based.coarm7_manipulation.assets.coarm7_single import (
        COARM7_CFG,
    )
    from modi_isaac_lab.tasks.manager_based.coarm7_manipulation.reach.reach_bi_env_cfg import (
        ReachSceneCfg as BimanualReachSceneCfg,
    )
    from modi_isaac_lab.tasks.manager_based.coarm7_manipulation.reach.reach_env_cfg import (
        ReachSceneCfg as SingleArmReachSceneCfg,
    )

    models = {
        "single": COARM7_CFG,
        "bimanual": COARM7_BIMANUAL_CFG,
        "pedestal": COARM7_PEDESTAL_CFG,
        "cell": COARM7_CELL_CFG,
    }

    cfg = models[asset].copy()
    cfg.prim_path = "{ENV_REGEX_NS}/Robot"
    if asset == "single":
        # Use the single-arm mounting height and leave the trajectory's workspace clear.
        scene_cfg = SingleArmReachSceneCfg(num_envs=1, env_spacing=3.0, robot=cfg, table=None)
    else:
        scene_cfg = BimanualReachSceneCfg(num_envs=1, env_spacing=3.0, robot=cfg)
    return InteractiveScene(scene_cfg)
