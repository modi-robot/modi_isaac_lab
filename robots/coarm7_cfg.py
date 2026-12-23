"""CoArm7 双臂，目标版本为 Isaac Lab 2.3。"""
import json
from pathlib import Path

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
import isaaclab.sim as sim_utils


ASSETS = Path(__file__).resolve().parents[1] / 'assets'
MANIFEST = json.loads((ASSETS / 'manifest.json').read_text())
COARM7_CFG = ArticulationCfg(
    prim_path='/World/CoArm7',
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(ASSETS / MANIFEST['asset']),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos=MANIFEST['initial_positions'].copy(),
        joint_vel={'.*': 0.0},
    ),
    # 保留 USD 中逐关节设定的物理伺服增益，避免把 Nm/度当作 Nm/弧度。
    actuators={
        'position': ImplicitActuatorCfg(
            joint_names_expr=list(MANIFEST['joint_names']),
            stiffness=None,
            damping=None,
            effort_limit_sim={n: v['effort'] for n, v in MANIFEST['limits'].items()},
            velocity_limit_sim={n: v['velocity'] for n, v in MANIFEST['limits'].items()},
        ),
    },
)
