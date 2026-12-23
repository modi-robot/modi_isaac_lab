"""Event scoring for uninterrupted alternating throws. No action is synthesized here."""
import torch
from .world import World, PERIOD


class PassTask(World):
    def __init__(self, n, device):
        super().__init__(n, device)
        self.gravity = self.tensor([0.,0.,-9.81*PERIOD])
        self.age = self.zeros()
        self.steps = self.zeros()
        self.count = self.zeros()
        self.returns = self.zeros()
        self.throw_seen = self.zeros().bool()
        self.since_grip = self.zeros()
        self.arrival = self.zeros()
        self.air = self.zeros()
        self.high = self.zeros(7)
        self.start = self.zeros(3)
        self.rising = self.zeros().bool()
        self.clear = self.zeros().bool()
        self.flew = self.zeros().bool()
        self.hold = self.zeros()
        self.reached = self.zeros().bool()

    def reset(self, ids, start_count):
        if len(ids):
            super().reset(ids, start_count)
            for t in (self.age,self.steps,self.count,self.returns,self.throw_seen,
                      self.arrival,self.air,self.high,self.start,self.rising,self.clear,
                      self.flew,self.hold,self.reached):
                t[ids] = 0
            self.since_grip[ids] = 100

    def step(self, action):
        old_ball = self.ball.data.root_pos_w.clone()
        old_v = self.ball.data.root_lin_vel_w.clone()
        old_palm = self.hands()[0]
        effort = .002*action.square().mean(-1) + .004*(action-self.prev).square().mean(-1)
        touched = self.drive(action)
        self.age += 1
        self.steps += 1
        i, src, dst = self.row, self.source, 1-self.source
        ball, v = self.ball.data.root_pos_w, self.ball.data.root_lin_vel_w
        palm = self.hands()[0]
        palm_v = (palm-old_palm)/PERIOD
        delta = palm-ball[:,None]
        dist = delta.norm(dim=-1)
        d0, d1 = dist[i,src], dist[i,dst]
        pad = self.pads()
        pinched = pad.amin(-1)>.03
        grasped = pinched[i,src] & (d0<.023)
        self.since_grip = torch.where(grasped,0.,self.since_grip+1)
        recent = self.since_grip<=3

        # An eligible toss starts beside the serving gripper. Require uninterrupted
        # gravity-only motion. A rebound from a robot link cannot become a catch.
        no_impulse = (v-old_v-self.gravity).norm(dim=-1)<.036
        free = (~touched) & no_impulse
        start = free & (self.air == 0)
        self.air = torch.where(free,self.air+1,0.)
        self.start = torch.where(start[:,None],old_ball,self.start)
        from_hand = (old_ball-old_palm[i,src]).norm(dim=-1)<.065
        self.rising = torch.where(start, recent & from_hand & (old_v[:,2]>.32),self.rising)
        self.clear = free & (self.clear | (dist.amin(-1)>.038))
        travel = (ball[:,:2]-self.start[:,:2]).norm(dim=-1)
        legal = self.rising & self.clear & (self.air>=3) & (travel>=.06)
        launched = legal & ~self.flew
        # The first impact must be at the receiving gripper. Allow a short
        # squeeze but invalidate a rebound that leaves this gripper.
        arrived = self.flew & (touched | (self.arrival>0))
        self.arrival = torch.where(arrived,self.arrival+1,0.)
        intercepted = arrived & ((d1>.047)|(d0<.035)|(self.arrival>13))
        self.flew = (self.flew|legal) & ~intercepted
        self.throw_seen |= legal
        speed = (v-palm_v[i,dst]).norm(dim=-1)
        settled = self.flew & pinched[i,dst] & (d1<.022) & (speed<.30) & (d0>.060)
        self.hold = torch.where(settled,self.hold+1,0.)
        caught = self.hold>=5
        self.count += caught
        self.reached |= self.flew & (d1<.045)

        # Only improvements within each exchange earn progress. All distances use
        # current moving hands. No reference joints, landing point or release time.
        direction = delta[i,dst,:2]/d1[:,None].clamp_min(.025)
        forward = (direction*v[:,:2]).sum(-1)
        lift = (v[:,2]/1.1).clamp(0,1)
        aim = (forward/.85).clamp(0,1)
        carry = recent & (d0<.04)
        warm = carry*(.09*lift+.05*aim+.14*lift*aim)
        release = free*self.rising*(self.air/3).clamp_max(1)*(.08+.28*aim)
        flying = free*self.rising*self.clear*(travel/.06).clamp_max(1)*.30
        proximity = self.flew*(2.0*torch.exp(-d1/.11)+3.5*torch.exp(-d1/.035))
        gentle = self.flew*torch.exp(-d1/.045-speed/.8)*1.8
        grip = self.hold*.65
        potential = torch.stack((warm,release,flying,proximity,gentle,grip,.40*launched),dim=1)
        improve = (potential-self.high).clamp_min(0.)
        self.high += improve
        # No recurring reward for hovering or shaking. Failed throws cannot
        # repeatedly earn launch credit in one exchange.
        reward = improve.sum(-1) - effort - .023
        reward += caught*(14.+self.count.clamp_max(4)*3.)
        local_z = ball[:,2]-self.scene.env_origins[:,2]
        out = (local_z<.33) | (dist.amin(dim=-1)>1.15)
        expired = (self.age>=80) & ~caught
        failed = out | expired | intercepted
        reward -= failed*1.65
        # True time limit only for a long, continuing rally.
        truncated = (self.steps>=640) & ~failed
        self.returns += reward
        done = failed | truncated
        stats = torch.stack((done, done & self.throw_seen, done & self.reached,
                             done & (self.count>=1), done & (self.count>=2),
                             done*self.count, done*self.returns),dim=-1)
        self.source = torch.where(caught,dst,src)
        self.since_grip.masked_fill_(caught,0)
        for t in (self.flew,self.rising,self.clear,self.age,self.air,self.hold,self.arrival):
            t.masked_fill_(caught,0)
        self.high.masked_fill_(caught[:,None],0)
        return reward, failed, truncated, stats
