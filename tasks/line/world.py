"""Single workpiece per lane. The motor drives a massive belt segment, never the workpiece."""
import json
from pathlib import Path
import torch
import isaaclab.sim as sim
from isaaclab.assets import RigidObjectCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_apply_inverse

from ..dimm.scene import (DimmSceneCfg, DimmWorld, FINGERS, DT, PERIOD,
                              SUBSTEPS, CONTACT)

HERE=Path(__file__).resolve().parent
BELT_Y=.26
BELT_Z=.59
SLOT_Y=-.26


@configclass
class LineCfg(DimmSceneCfg):
    belt=RigidObjectCfg(prim_path='{ENV_REGEX_NS}/Belt',
        spawn=sim.CuboidCfg(size=(.52,.210,.034),collision_props=CONTACT,
            rigid_props=sim.RigidBodyPropertiesCfg(disable_gravity=True,
                        solver_position_iteration_count=16,solver_velocity_iteration_count=4),
            mass_props=sim.MassPropertiesCfg(mass=2000.),
            physics_material=sim.RigidBodyMaterialCfg(static_friction=.98,dynamic_friction=.85,restitution=0.),
            visual_material=sim.PreviewSurfaceCfg(diffuse_color=(.07,.16,.20))),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(.42,BELT_Y,BELT_Z-.017)))
    touch=ContactSensorCfg(prim_path='{ENV_REGEX_NS}/Dimm',
                          filter_prim_paths_expr=FINGERS+['{ENV_REGEX_NS}/Fixture','{ENV_REGEX_NS}/Belt'])


class LineWorld(DimmWorld):
    def __init__(self,n,device,scene_type=LineCfg):
        super().__init__(n,device,scene_type)
        self.belt=self.scene['belt']
        self.belt_v=torch.zeros((n,6),device=device)
        self.belt_v[:,0]=.035
        entries=json.loads((HERE/'starts.json').read_text())
        self.initial={k:self.tensor(v['q']).view(2,7) for k,v in entries.items()}
        self.initial_p={k:self.tensor(v['center']) for k,v in entries.items()}
        self.slot=self.tensor([.35,SLOT_Y,.59]).repeat(n,1)
        self.pick_shift=self.tensor([0.,.065,.010])
        self.inserts=self.tensor([[0.,.085,0.],[0.,-.085,0.]])
        self.axis=self.tensor([[0.,.065,.010],[0.,-.065,.010]]).expand(n,2,3).contiguous()

    def reset(self,ids,start='pick_up',speed=.035,x=.32,dy=0.,dx_slot=0.,
              dy_slot=0.,angle=.09,close=None):
        if not len(ids):
            return
        b=len(ids)
        self.scene.reset(ids)
        self.prev[ids]=0.
        q=self.initial[start].expand(b,2,7)
        grip=angle*torch.ones_like(q[:,:,:1])
        if start=='transfer':
            grip[:,0]=.653
        if start=='place_up':
            grip[:,1]=.653
        state=torch.cat((q,grip),-1).flatten(1)
        self.cmd[ids]=state
        if start in ('transfer','place_up'):
            self.cmd[ids,7 if start=='transfer' else 15]=.697 if close is None else close
        full=state[:,self.expand]
        self.robot.write_joint_state_to_sim(full,torch.zeros_like(full),env_ids=ids)
        self.belt_v[ids,0]=speed
        belt=self.belt.data.default_root_state[ids].clone()
        belt[:,:3]+=self.origins[ids]
        belt[:,7:]=self.belt_v[ids]
        self.belt.write_root_state_to_sim(belt,env_ids=ids)
        self.slot[ids,0]=.35+dx_slot
        self.slot[ids,1]=SLOT_Y+dy_slot
        fixture=self.fixture.data.default_root_state[ids,:7].clone()
        fixture[:,:3]=self.origins[ids]+self.slot[ids]
        self.fixture.write_root_pose_to_sim(fixture,env_ids=ids)
        board=self.module.data.default_root_state[ids].clone()
        if start in ('transfer','place_up'):
            board[:,:3]=self.initial_p[start]
        else:
            board[:,0]=x
            board[:,1]=BELT_Y+dy
            board[:,2]=BELT_Z+.0301
            board[:,7]=self.belt_v[ids,0]
        board[:,:3]+=self.origins[ids]
        self.module.write_root_state_to_sim(board,env_ids=ids)

    def points(self):
        p=self.module.data.root_pos_w-self.origins
        q=self.module.data.root_quat_w[:,None,:].expand(-1,2,-1).contiguous()
        return p[:,None]+quat_apply(q,self.axis)

    def integrate(self,steps=SUBSTEPS):
        self.robot.set_joint_position_target(self.cmd[:,self.expand])
        self.scene.write_data_to_sim()
        for _ in range(steps):
            # Velocity drive of the moving belt. Friction transports a free module.
            self.belt.write_root_velocity_to_sim(self.belt_v)
            self.sim.step(render=False)
            self.scene.update(DT)

    def contact_forces(self):
        f=self.touch.data.force_matrix_w[:,0].norm(dim=-1)
        return f[:,:8].reshape(self.n,2,2,2).amax(-1),f[:,8],f[:,9]

    def wrist_features(self):
        # Idealized, quantized pinhole detections. Not a real RGB detector.
        # Two board landmarks and two socket landmarks per wrist.
        obj=torch.cat([self.points(),self.slot[:,None]+self.inserts],1)
        d=self.robot.data
        center=d.body_link_pos_w[:,self.palm_ids]-self.origins[:,None]
        rot=d.body_link_quat_w[:,self.palm_ids,None].expand(-1,-1,4,-1).contiguous()
        local=quat_apply_inverse(rot,obj[:,None]-center[:,:,None])
        # Opposite rotations of the two wrists put the lens on the operator side.
        local[:,:,:,1]+=self.tensor([.055,-.055])[None,:,None]
        z=local[:,:,:,2]
        xy=local[:,:,:,:2]/(z.clamp_min(.04)[:,:,:,None]*1.2)
        valid=(z>.04)&(xy.abs().amax(-1)<1.)
        return torch.cat(((xy*128).round()/128*valid[:,:,:,None],valid[:,:,:,None]),-1).flatten(1)

    def observe(self):
        d=self.robot.data
        q=d.joint_pos[:,self.read]
        return torch.cat(((q-self.lo)*2/(self.hi-self.lo)-1,
            d.joint_vel[:,self.read]/self.vmax,(self.cmd-q)/.1,self.prev,self.wrist_features()),1)
