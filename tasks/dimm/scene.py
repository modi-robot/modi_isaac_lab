"""Two CoArm7 arms, one free DIMM surrogate and a five-piece open socket.
All lengths in metres. Local fixture origin is the middle of the socket floor.
"""
import json
from pathlib import Path

import torch
from isaacsim.core.utils import prims
import isaaclab.sim as sim
from isaaclab.assets import RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply

if __package__.startswith("coarm7_isaac_lab."):
    from ...robots.coarm7_cfg import COARM7_CFG, MANIFEST
else:  # Direct invocation from the source tree or ament share.
    from robots.coarm7_cfg import COARM7_CFG, MANIFEST

HERE = Path(__file__).resolve().parent
DT = .003
SUBSTEPS = 6
PERIOD = DT*SUBSTEPS
SIZE = (.016,.170,.060)
OFFSET = .130
SLOT = (.024,.178,.014)
CONTACT = sim.CollisionPropertiesCfg(contact_offset=.0005,rest_offset=0.)
FINGERS = ['{ENV_REGEX_NS}/CoArm7/'+s+'_4C2_'+f+'_'+pad
           for s in 'LR' for f in 'lr' for pad in '34']
GRAPHITE = (.055,.076,.105)
STEEL = (.20,.27,.36)
IVORY = (.84,.84,.77)


def box(path, center, size, color, solid=True):
    cfg = sim.CuboidCfg(size=size, collision_props=CONTACT if solid else None,
                        visual_material=sim.PreviewSurfaceCfg(diffuse_color=color))
    cfg.func(path,cfg,translation=center)


@sim.clone
def spawn_fixture(prim_path, cfg, translation=None, orientation=None, **kwargs):
    root = prims.create_prim(prim_path,prim_type='Xform',translation=translation,orientation=orientation)
    # Separate convex parts, with no collision hull spanning the mouth of the socket.
    box(prim_path+'/socket_floor',(0.,0.,-.003),(.036,.190,.006),GRAPHITE)
    for sign,label in ((-1,'a'),(1,'b')):
        box(prim_path+'/side_'+label,(sign*.015,0.,.007),(.006,.178,.014),GRAPHITE)
        box(prim_path+'/end_'+label,(0.,sign*.092,.007),(.036,.006,.014),IVORY)
        box(prim_path+'/post_'+label,(0.,sign*.096,-.299),(.068,.063,.544),STEEL)
    box(prim_path+'/deck',(0.,0.,-.0165),(.13,.34,.021),STEEL)
    box(prim_path+'/base',(0.,0.,-.5805),(.13,.34,.019),GRAPHITE)
    sim.define_rigid_body_properties(prim_path,cfg.rigid_props)
    return root


@sim.clone
def spawn_module(prim_path, cfg, translation=None, orientation=None, **kwargs):
    root=prims.create_prim(prim_path,prim_type='Xform',translation=translation,orientation=orientation)
    shape = sim.CuboidCfg(size=SIZE,collision_props=CONTACT,
                          physics_material=sim.RigidBodyMaterialCfg(
                              static_friction=1.15,dynamic_friction=.95,restitution=0.),
                          visual_material=sim.PreviewSurfaceCfg(diffuse_color=(.019,.37,.20)))
    shape.func(prim_path+'/board',shape,translation=(0.,0.,0.))
    # Cosmetic details have neither mass nor collision surfaces.
    for sign,label in ((-1,'a'),(1,'b')):
        box(prim_path+'/edge_'+label,(sign*.00805,0.,-.025),(.0001,.16,.009),(.98,.59,.06),False)
        for i in range(6):
            box(prim_path+'/ic_'+label+str(i),(sign*.0081,(i-2.5)*.018,.002),
                (.0002,.014,.028),GRAPHITE,False)
    sim.define_mass_properties(prim_path,cfg.mass_props)
    sim.define_rigid_body_properties(prim_path,cfg.rigid_props)
    return root


@configclass
class DimmSceneCfg(InteractiveSceneCfg):
    robot = COARM7_CFG.replace(prim_path='{ENV_REGEX_NS}/CoArm7')
    fixture = RigidObjectCfg(prim_path='{ENV_REGEX_NS}/Fixture',
        spawn=sim.RigidObjectSpawnerCfg(func=spawn_fixture,
            rigid_props=sim.RigidBodyPropertiesCfg(kinematic_enabled=True,disable_gravity=True)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(.35,0.,.59)))
    module = RigidObjectCfg(prim_path='{ENV_REGEX_NS}/Dimm',
        spawn=sim.RigidObjectSpawnerCfg(func=spawn_module,activate_contact_sensors=True,
            rigid_props=sim.RigidBodyPropertiesCfg(disable_gravity=False,max_depenetration_velocity=.45,
                        solver_position_iteration_count=24,solver_velocity_iteration_count=6),
            mass_props=sim.MassPropertiesCfg(mass=.045)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(.35,0.,.66)))
    touch = ContactSensorCfg(prim_path='{ENV_REGEX_NS}/Dimm',
                            filter_prim_paths_expr=FINGERS+['{ENV_REGEX_NS}/Fixture'])


class DimmWorld:
    def __init__(self, n, device, scene_type=DimmSceneCfg):
        self.n,self.device = n,device
        self.sim=sim.SimulationContext(sim.SimulationCfg(dt=DT,device=device))
        self.scene=InteractiveScene(scene_type(num_envs=n,env_spacing=3.))
        self.robot,self.module,self.fixture,self.touch = (
            self.scene[k] for k in ('robot','module','fixture','touch'))
        self.sim.reset()
        self.origins=self.scene.env_origins
        self.row=torch.arange(n,device=device)
        data=json.loads((HERE/'starts.json').read_text())
        self.seed_q=self.tensor([s['q'] for s in data])
        self.seed_p=self.tensor([s['center'] for s in data])
        assert all(abs(s['yaw'])<1e-6 for s in data)
        names=self.robot.joint_names
        motors=MANIFEST['command_names']
        assert motors==[j for s in 'LR' for j in [f'{s}_joint{k}' for k in range(1,8)]+[s+'_4C2_r_1_joint']]
        mimic=MANIFEST['mimic']
        assert all(v['multiplier']==1. and v['offset']==0. for v in mimic.values())
        self.expand=[motors.index(mimic[m]['joint'] if m in mimic else m) for m in names]
        self.read=[names.index(m) for m in motors]
        self.lo,self.hi,self.vmax=self.tensor([[MANIFEST['limits'][m][k] for m in motors]
                                              for k in ('lower','upper','velocity')])
        self.palm_ids=[self.robot.body_names.index(s+'_4C2_base_link') for s in 'LR']
        self.pad_offset=self.tensor([0.,0.,OFFSET]).expand(n,2,3).contiguous()
        self.edge_offset=self.tensor([[0.,.085,-.03],[0.,-.085,-.03]]).expand(n,2,3).contiguous()
        self.cmd=self.tensor([[0.]*16]).repeat(n,1)
        self.prev=self.cmd.clone()

    def tensor(self,x):
        return torch.as_tensor(x,dtype=torch.float32,device=self.device)

    def reset_grasp(self,ids,seed,shift=None,angle=.653,close=.715):
        """A curriculum start already in hand. No constraint connects the board to either hand."""
        if not len(ids):
            return
        self.scene.reset(ids)
        arm=self.seed_q[seed]
        grip=torch.full_like(arm[:,:,:1],angle)
        q=torch.cat([arm,grip],-1).flatten(1)
        self.prev[ids]=0.
        self.cmd[ids]=q
        self.cmd[ids,7]=close
        self.cmd[ids,15]=close
        q=q[:,self.expand]
        self.robot.write_joint_state_to_sim(q,torch.zeros_like(q),env_ids=ids)
        state=self.module.data.default_root_state[ids].clone()
        state[:,:3]=self.origins[ids]+self.seed_p[seed]
        self.module.write_root_state_to_sim(state,env_ids=ids)
        fixture=self.fixture.data.default_root_state[ids,:7].clone()
        fixture[:,:3]+=self.origins[ids]
        if shift is not None:
            fixture[:,:3]+=shift
        self.fixture.write_root_pose_to_sim(fixture,env_ids=ids)

    def palms(self):
        d=self.robot.data
        return d.body_link_pos_w[:,self.palm_ids]-self.origins[:,None,:]+quat_apply(
            d.body_link_quat_w[:,self.palm_ids],self.pad_offset)

    def ends(self):
        p=self.module.data.root_pos_w-self.origins
        q=self.module.data.root_quat_w[:,None,:].expand(-1,2,-1).contiguous()
        return p[:,None,:]+quat_apply(q,self.edge_offset)

    def contacts(self):
        f=self.touch.data.force_matrix_w[:,0].norm(dim=-1)
        return f[:,:8].reshape(self.n,2,2,2).amax(-1),f[:,8]

    def integrate(self,steps=SUBSTEPS):
        self.robot.set_joint_position_target(self.cmd[:,self.expand])
        self.scene.write_data_to_sim()
        for _ in range(steps):
            self.sim.step(render=False)
            self.scene.update(DT)

    def drive(self,action):
        # 14 independent arm velocities plus one actuator per parallel jaw.
        q=self.robot.data.joint_pos[:,self.read]
        vel=self.vmax.clamp_max(.7)
        self.cmd=(self.cmd+action.clamp(-1.,1.)*vel*PERIOD).clamp(q-.10,q+.10).clamp(self.lo,self.hi)
        self.prev.copy_(action)
        self.integrate()
