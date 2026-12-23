"""Isaac Lab 2.3 PhysX scenes. Only import after starting SimulationApp."""
import isaaclab.sim as sim
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass

from ...robots.coarm7_cfg import COARM7_CFG
from .terms import EDGE, LIFT_DIM, NUM_ACTIONS, REACH_DIM, TABLE


@configclass
class ReachScene(InteractiveSceneCfg):
    robot = COARM7_CFG.replace(prim_path="{ENV_REGEX_NS}/CoArm7")
    sky = AssetBaseCfg(prim_path="/World/Sky", spawn=sim.DomeLightCfg(intensity=1400.))


@configclass
class LiftScene(ReachScene):
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim.CuboidCfg(
            size=(.384, .944, .04),
            collision_props=sim.CollisionPropertiesCfg(contact_offset=.001, rest_offset=0.),
            visual_material=sim.PreviewSurfaceCfg(diffuse_color=(.32, .36, .38))),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(.37, 0., TABLE-.020)))
    cube = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        spawn=sim.CuboidCfg(
            size=(EDGE, EDGE, EDGE), activate_contact_sensors=True,
            collision_props=sim.CollisionPropertiesCfg(contact_offset=.001, rest_offset=0.),
            rigid_props=sim.RigidBodyPropertiesCfg(
                disable_gravity=False, max_depenetration_velocity=.5,
                solver_position_iteration_count=16, solver_velocity_iteration_count=4),
            mass_props=sim.MassPropertiesCfg(mass=.06),
            physics_material=sim.RigidBodyMaterialCfg(
                static_friction=1., dynamic_friction=.85, restitution=.0),
            visual_material=sim.PreviewSurfaceCfg(diffuse_color=(.05, .35, .92))),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(.34, .26, TABLE+EDGE/2+.00002)))
    touch = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        filter_prim_paths_expr=[
            "{ENV_REGEX_NS}/CoArm7/" + f"{side}_4C2_{finger}_{pad}"
            for side in "LR" for finger in "lr" for pad in "34"])


@configclass
class ReachCfg(DirectRLEnvCfg):
    lift: bool = False
    decimation = 5
    episode_length_s = 5.
    action_space = NUM_ACTIONS
    observation_space = REACH_DIM
    state_space = 0
    sim = sim.SimulationCfg(dt=.004, render_interval=decimation)
    scene = ReachScene(num_envs=64, env_spacing=3., replicate_physics=True)


@configclass
class LiftCfg(ReachCfg):
    lift: bool = True
    episode_length_s = 8.
    observation_space = LIFT_DIM
    scene = LiftScene(num_envs=64, env_spacing=3., replicate_physics=True)
