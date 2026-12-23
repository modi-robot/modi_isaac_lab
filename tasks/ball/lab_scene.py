"""CoArm7 + 自由刚体球。只有重置允许写入球状态，运动完全来自 PhysX。"""
import json
from pathlib import Path

import torch
import isaaclab.sim as sim
from isaaclab.assets import RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply

if __package__.startswith("coarm7_isaac_lab."):
    from ...robots.coarm7_cfg import COARM7_CFG, MANIFEST
else:  # Direct invocation from the source tree or ament share.
    from robots.coarm7_cfg import COARM7_CFG, MANIFEST


POSES = json.loads(Path(__file__).with_name('poses.json').read_text())
DT = .003
HOLD = .37


@configclass
class ArenaCfg(InteractiveSceneCfg):
    robot = COARM7_CFG.replace(prim_path='{ENV_REGEX_NS}/CoArm7')
    ball = RigidObjectCfg(
        prim_path='{ENV_REGEX_NS}/Ball',
        spawn=sim.SphereCfg(
            radius=POSES['radius'],
            rigid_props=sim.RigidBodyPropertiesCfg(
                disable_gravity=False, max_depenetration_velocity=1.,
                solver_position_iteration_count=16, solver_velocity_iteration_count=4),
            collision_props=sim.CollisionPropertiesCfg(contact_offset=.001, rest_offset=0.),
            mass_props=sim.MassPropertiesCfg(mass=.03),
            physics_material=sim.RigidBodyMaterialCfg(
                static_friction=1., dynamic_friction=.85, restitution=.02),
            visual_material=sim.PreviewSurfaceCfg(diffuse_color=(.92, .17, .02))),
        init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(POSES['L']['position'])))


class Arena:
    def __init__(self, count, device):
        self.n, self.device = count, device
        self.watch = False
        self.frame = 0
        self.sim = sim.SimulationContext(sim.SimulationCfg(dt=DT, device=device))
        self.scene = InteractiveScene(ArenaCfg(num_envs=count, env_spacing=4.0))
        self.robot, self.ball = self.scene['robot'], self.scene['ball']
        self.sim.reset()
        self.origin = self.scene.env_origins
        self.idx = torch.arange(count, device=device)
        names = self.robot.joint_names
        if len(names) != 26 or set(names) != set(MANIFEST['joint_names']):
            raise RuntimeError('关节表不匹配')
        self.joints = torch.tensor([[names.index(f'{s}_joint{i}') for i in range(1,8)]
                                    for s in 'LR'], device=device)
        self.grips = torch.tensor([[i for i,n in enumerate(names) if n.startswith(s+'_4C2_')]
                                   for s in 'LR'], device=device)
        self.palm = [self.robot.body_names.index(s+'_4C2_base_link') for s in 'LR']
        self.offset = self.tensor(POSES['offset']).expand(count, 2, 3).contiguous()
        self.rest = self.tensor([POSES[s]['q'] for s in 'LR'])
        self.targets = self.tensor([POSES[s]['position'] for s in 'LR'])
        self.q0 = torch.zeros((count,26),device=device)
        self.q0[:,self.joints] = self.rest
        self.limits = self.tensor([[MANIFEST['limits'][j][k] for j in names] for k in ('lower','upper')])
        self.command = self.q0.clone()

    def tensor(self, data):
        return torch.as_tensor(data, dtype=torch.float32, device=self.device)

    def reset(self, ids, side, jitter=0.):
        if ids.numel() == 0:
            return
        q = self.q0[ids]
        q[torch.arange(len(ids), device=self.device)[:,None], self.grips[side[ids]]] = .25
        self.scene.reset(ids)
        self.robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=ids)
        self.command[ids] = q
        ball = self.ball.data.default_root_state[ids].clone()
        ball[:,:3] = self.origin[ids] + self.targets[side[ids]]
        ball[:,2] += .001
        ball[:,:2] += (torch.rand_like(ball[:,:2])*2.-1.)*jitter
        self.ball.write_root_state_to_sim(ball, env_ids=ids)

    def palms(self):
        data = self.robot.data
        return (data.body_link_pos_w[:,self.palm] - self.origin[:,None,:]
                + quat_apply(data.body_link_quat_w[:,self.palm], self.offset))

    def pos(self):
        return self.ball.data.root_pos_w - self.origin

    def vel(self):
        return self.ball.data.root_lin_vel_w

    def step(self, command):
        self.robot.set_joint_position_target(command)
        self.scene.write_data_to_sim()
        self.frame += 1
        # 图形更新单独进行，确保观看与训练执行相同数量、相同步长的物理积分。
        self.sim.step(render=False)
        self.scene.update(DT)
        if self.watch and self.frame%5==0:
            self.sim.render()
