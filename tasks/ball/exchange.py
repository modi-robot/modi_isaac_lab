"""一次策略决策对应一次抛接。一个 episode 中只要接稳就直接反向继续。"""
import torch
from .lab_scene import Arena, DT, HOLD

ACT = 6
STRIDE = 3


def smooth(t):
    u = t.clamp(0., 1.)
    return u*u*(3.-2.*u)


class Exchange(Arena):
    def __init__(self, n, device, jitter=.0003):
        super().__init__(n, device)
        q = self.tensor([.63597,-1.36297,-1.10396,-1.59004,-1.5924,-.22712,-.65026])
        self.rest = torch.stack((q,-q))
        self.q0[:, self.joints] = self.rest
        self.targets = self.tensor([[.377,.104,1.03353],[.377,-.104,1.03353]])
        self.release = self.tensor([.51174,-1.35854,-1.02706,-1.70826,-1.59278,-.28795,-.42169])
        self.swing = self.tensor([-3.5,-2.55779,.9667,1.15078,1.31672,-.11059,3.09603])
        self.time = torch.arange(-120,240,device=device)[:,None,None]*DT
        self.side = self.idx%2
        self.streak = torch.zeros_like(self.idx)
        self.finger_ids = torch.tensor([
            [self.robot.joint_names.index(f'{arm}_4C2_{finger}_1_joint') for finger in 'lr']
            for arm in 'LR'], device=device)
        self.jitter = jitter
        self.reset(self.idx,self.side,jitter)

    def motion(self, action):
        # 参考抛掷曲线，策略调整发力方向、速度、松手和合爪时机。
        t = self.time
        a = action.unsqueeze(0)
        u = self.swing.expand(self.n,7).clone()
        u[:,0] += .23*action[:,0]
        u[:,1] += .44*action[:,1]
        u[:,3] += .43*action[:,2]
        u[:,6] += .36*action[:,3]
        pre = self.release-.16*u
        throw = self.rest[0]+smooth((t+.32)/.25)*(pre-self.rest[0])
        throw = throw+t.clamp(0.,.206)*u
        throw += smooth((t-.24)/.36)*(self.rest[0]-throw)
        throw_grip = (t<.176+.033*a[...,4:5]).float()*HOLD
        catch_grip = (t>.43+.057*a[...,5:6]).float()*HOLD
        left = (self.side==0)[None,:,None]
        out = self.q0.expand(len(t),-1,-1).clone()
        out[:,:,self.joints[0]] = torch.where(left,throw,self.rest[0])
        out[:,:,self.joints[1]] = torch.where(left,self.rest[1],-throw)
        out[:,:,self.grips[0]] = torch.where(left,throw_grip,catch_grip)
        out[:,:,self.grips[1]] = torch.where(left,catch_grip,throw_grip)
        return torch.clamp(out,self.limits[0],self.limits[1])

    def rollout(self, action, trace=False):
        cmd = self.motion(action)
        path, vel, joint = [], [], []
        for k,q in enumerate(cmd.unbind()):
            self.step(q)
            if k==119:
                prepared=(self.pos()-self.palms()[self.idx,self.side]).norm(dim=-1)
            if (k+1)%STRIDE == 0:
                path.append(self.pos())
                vel.append(self.vel().clone())
                if trace:
                    joint.append(self.robot.data.joint_pos.clone())
        path = torch.stack(path)
        vel = torch.stack(vel)
        if not torch.isfinite(path).all():
            raise RuntimeError('非有限球位置')
        p = self.palms()
        goal = p[self.idx,1-self.side]
        dist = (path-goal).norm(dim=-1)
        # 检验至少 45 ms 的自由飞行。速度变化需与重力一致。
        dv = (vel[1:]-vel[:-1])/(STRIDE*DT)
        free = (dv-self.tensor([0.,0.,-9.81])).norm(dim=-1)<.45
        flight = (free.unfold(0,5,1).all(-1) & (path[3:-2,:,2]>1.057)).any(0)
        held = (dist[-14:].amax(0)<.016)&(vel[-14:].norm(dim=-1).amax(0)<.16)
        landed = dist[62:].amin(0)
        fingers = self.robot.data.joint_pos[
            self.idx[:,None],self.finger_ids[1-self.side]]
        # 球被两侧手指夹住时，主指节在约 0.27 rad 处受阻。空合拢会到 0.37。
        blocked = ((fingers>.21)&(fingers<HOLD-.03)).all(-1)
        success = flight & held & blocked
        if trace:
            self.last = {'p':path,'v':vel,'q':torch.stack(joint),'action':action,
                         'names':list(self.robot.joint_names),'side':self.side.clone(),
                         'fingers':fingers, 'goal':goal,'flight':flight,'held':held}
        return dict(flight=flight, success=success, near=landed, height=path[:,:,2].amax(0),
                    hold_dist=dist[-1],landing_x=path[-1,:,0]-goal[:,0],prepared=prepared)
