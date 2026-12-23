"""CoArm7. Only reset writes a state. The policy commands all sixteen motors."""
import json
from pathlib import Path

import torch
import isaaclab.sim as sim
from isaaclab.assets import RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_apply_inverse

if __package__.startswith("coarm7_isaac_lab."):
    from ...robots.coarm7_cfg import COARM7_CFG, MANIFEST
else:  # Direct invocation from the source tree or ament share.
    from robots.coarm7_cfg import COARM7_CFG, MANIFEST

DT, SUBSTEPS = .004, 6
PERIOD = DT * SUBSTEPS
RADIUS = .024
FINGERS = ['{ENV_REGEX_NS}/CoArm7/'+s+'_4C2_'+f+'_'+pad
           for s in 'LR' for f in 'lr' for pad in '34']


@configclass
class Scene(InteractiveSceneCfg):
    robot = COARM7_CFG.replace(prim_path='{ENV_REGEX_NS}/CoArm7')
    ball = RigidObjectCfg(
        prim_path='{ENV_REGEX_NS}/Ball',
        spawn=sim.SphereCfg(
            radius=RADIUS, activate_contact_sensors=True,
            rigid_props=sim.RigidBodyPropertiesCfg(
                disable_gravity=False, max_depenetration_velocity=1.,
                solver_position_iteration_count=16, solver_velocity_iteration_count=4),
            collision_props=sim.CollisionPropertiesCfg(contact_offset=.001, rest_offset=0.),
            mass_props=sim.MassPropertiesCfg(mass=.03),
            physics_material=sim.RigidBodyMaterialCfg(
                static_friction=1., dynamic_friction=.85, restitution=.02),
            visual_material=sim.PreviewSurfaceCfg(diffuse_color=(.92, .17, .02))),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0., 0., 2.5)))
    touch = ContactSensorCfg(prim_path='{ENV_REGEX_NS}/Ball', filter_prim_paths_expr=FINGERS)


class World:
    def __init__(self, n, device):
        self.n, self.device = n, device
        self.sim = sim.SimulationContext(sim.SimulationCfg(dt=DT, device=device))
        self.scene = InteractiveScene(Scene(num_envs=n, env_spacing=4.))
        self.robot, self.ball, self.touch = (self.scene[k] for k in ('robot', 'ball', 'touch'))
        self.sim.reset()
        self.row = torch.arange(n, device=device)
        self.starts = self.tensor(json.loads(Path(__file__).with_name('starts.json').read_text()))
        names = self.robot.joint_names
        motors = MANIFEST['command_names']
        assert motors == [j for s in 'LR' for j in (
            [f'{s}_joint{i}' for i in range(1, 8)]+[s+'_4C2_r_1_joint'])]
        followers = MANIFEST['mimic']
        assert all(v['multiplier']==1 and v['offset']==0 for v in followers.values())
        self.read = [names.index(m) for m in motors]
        self.expand = [motors.index(followers[m]['joint'] if m in followers else m) for m in names]
        self.lo, self.hi, self.speed = self.tensor(
            [[MANIFEST['limits'][m][k] for m in motors] for k in ('lower','upper','velocity')])
        self.palm_id = [self.robot.body_names.index(s+'_4C2_base_link') for s in 'LR']
        self.offset = self.tensor([0.,0.,.121]).expand(n,2,3).contiguous()
        self.cam = self.tensor([-.055,0.,0.])
        self.cmd = self.zeros(16)
        self.prev = self.zeros(16)
        self.last_box = self.zeros(2,4)
        self.source = self.row.clone() % 2

    def tensor(self, data):
        return torch.as_tensor(data, dtype=torch.float32, device=self.device)

    def zeros(self, *shape):
        return torch.zeros((self.n, *shape), device=self.device)

    def reset(self, ids, start_count):
        if not len(ids):
            return
        size = len(ids)
        idx = torch.randint(start_count, (size,), device=self.device)
        side = torch.randint(2, (size,), device=self.device)
        self.source[ids] = side
        arm = self.starts[idx] + (torch.rand_like(self.starts[idx])-.5)*.009
        grip = torch.rand((size,2,1), device=self.device)*.12
        grip.scatter_(1, side[:,None,None], .25)
        q = torch.cat((arm,grip), -1).reshape(size,16)
        full = q[:,self.expand]
        self.scene.reset(ids)
        self.robot.write_joint_state_to_sim(full, torch.zeros_like(full), env_ids=ids)
        self.prev[ids] = 0
        self.cmd[ids] = q
        self.cmd[ids,side*8+7] = .34
        palm, _, _ = self.hands()
        state = self.ball.data.default_root_state[ids].clone()
        state[:,:3] = palm[ids,side]
        state[:,2] += .001
        state[:,:2] += (torch.rand_like(state[:,:2])-.5)*.001
        self.ball.write_root_state_to_sim(state, env_ids=ids)
        self.last_box[ids] = 0

    def hands(self):
        d = self.robot.data
        p, rot = d.body_link_pos_w[:,self.palm_id], d.body_link_quat_w[:,self.palm_id]
        return p + quat_apply(rot,self.offset), p, rot

    def box(self):
        # Ideal wrist pinhole projection, deliberately no world XYZ, phase or target.
        _, p, rot = self.hands()
        rel = quat_apply_inverse(rot,self.ball.data.root_pos_w[:,None]-p) - self.cam
        depth = rel[:,:,2].clamp_min(.04)
        x, y = rel[:,:,0]/depth, rel[:,:,1]/depth
        visible = (rel[:,:,2]>.04)&(x.abs()<1.5)&(y.abs()<1.125)
        box = torch.stack((x/1.5,y/1.125,RADIUS/depth,torch.ones_like(x)),dim=-1)
        return (box*128).round()/128 * visible[:,:,None]

    def observe(self):
        d = self.robot.data
        q = d.joint_pos[:,self.read]
        box = self.box()
        change = (box[:,:,:3]-self.last_box[:,:,:3])*box[:,:,3:]*self.last_box[:,:,3:]
        return torch.cat(((q-self.lo)*2/(self.hi-self.lo)-1,
                          d.joint_vel[:,self.read]/self.speed,(self.cmd-q)/.15,self.prev,
                          box.flatten(1), (change*6).clamp(-1,1).flatten(1)),dim=1)

    def drive(self, action):
        self.last_box.copy_(self.box())
        q = self.robot.data.joint_pos[:,self.read]
        delta = action.clamp(-1,1)*self.speed*PERIOD
        self.cmd = (self.cmd+delta).clamp(q-.15,q+.15).clamp(self.lo,self.hi)
        self.robot.set_joint_position_target(self.cmd[:,self.expand])
        self.scene.write_data_to_sim()
        contact = torch.zeros(self.n,dtype=torch.bool,device=self.device)
        for _ in range(SUBSTEPS):
            self.sim.step(render=False)
            self.scene.update(DT)
            contact |= self.touch.data.net_forces_w[:,0].norm(dim=-1) > .008
        self.prev.copy_(action)
        return contact

    def pads(self):
        forces = self.touch.data.force_matrix_w
        return forces.norm(dim=-1).view(self.n,2,2,2).amax(-1)
