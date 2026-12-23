"""Randomized curriculum with an independent full-chain qualification group."""
import torch
from .world import LineWorld, PERIOD, BELT_Z


class LineTask(LineWorld):
    def __init__(self,n,device,training):
        super().__init__(n,device)
        self.training=training
        self.mode=self.row%8
        # 1/4 full episodes, 1/4 conveyor pinch, 1/4 handoff, 1/4 insert.
        self.mode=(self.mode//2).masked_fill(self.row>=training,0)
        self.age=torch.zeros(n,device=device,dtype=torch.long)
        self.stage=self.age.clone()
        self.timer=self.age.clone()
        self.stable=self.age.clone()
        self.lost=self.age.clone()
        self.returns=self.age.float()
        self.peak=self.returns.clone()
        self.fees=self.tensor([1.,2.,2.,4.,2.,5.,12.,0.])
        self.limits=torch.tensor([170,120,260,100,270,120,96,1],device=device)
        self.rate=self.vmax.clamp_max(.58)
        self.rate[[7,15]]=1.95

    def restart(self,ids,level):
        if not len(ids):
            return
        for arr in (self.age,self.stage,self.timer,self.stable,self.lost,self.returns,self.peak):
            arr[ids]=0
        for mode,key in enumerate(('pick_up','pick','transfer','place_up')):
            use=ids[self.mode[ids]==mode]
            if not len(use):
                continue
            # Independent starting poses, never used to compute actions or rewards.
            noise=torch.rand((5,len(use)),device=self.device)*2.-1.
            speed=.024+noise[0]*.006
            angle=.09
            x=.325+noise[1]*.009
            dy=noise[2]*.004
            shift=.002+.005*level
            if mode==1:
                speed=.005+.012*level+noise[0]*.002
                x=.349+noise[1]*.0008
                angle=.535-.19*level
            elif mode==2:
                angle=.53-.22*level
                self.stage[use]=2
            elif mode==3:
                self.stage[use]=4
            self.reset(use,start=key,speed=speed,x=x,dy=dy,angle=angle,
                       dx_slot=noise[3]*shift,dy_slot=noise[4]*shift)

    def step(self,action):
        cost=.001*action.square().mean(1)+.0015*(action-self.prev).square().mean(1)
        q=self.robot.data.joint_pos[:,self.read]
        self.cmd=(self.cmd+action.clamp(-1,1)*self.rate*PERIOD).clamp(q-.095,q+.095).clamp(self.lo,self.hi)
        self.prev.copy_(action)
        self.integrate()
        return self.score(cost)

    def score(self,cost):
        self.age+=1
        self.timer+=1
        s=self.stage
        pad,fixture,belt=self.contact_forces()
        q=self.robot.data.joint_pos[:,self.read][:,[7,15]]
        dist=(self.points()-self.palms()).norm(dim=2)
        held=(pad.amin(-1)>.04)&(dist<.023)
        open_hand=(q<.535)&(pad.amax(-1)<.02)
        left,right=held.unbind(1)
        bottom=self.ends()
        delta=bottom-(self.slot[:,None]+self.inserts)
        # The worse of the two edge errors matters. The midpoint alone is insufficient.
        xy=delta[:,:,:2].norm(dim=-1).amax(1)
        dz=delta[:,:,2]
        high=dz.amax(1)
        low=dz.amin(1)
        tilt=high-low
        free=(belt<.03)&(fixture<.03)&(low>.021)
        speed=self.module.data.root_lin_vel_w.norm(dim=1)
        omega=self.module.data.root_ang_vel_w.norm(dim=1)
        lined=(xy<.0038)&(low>=.013)&(high<.100)&(tilt<.004)
        seated=(xy<.0048)&(dz.abs().amax(1)<.0015)&(fixture>.08)&(tilt<.002)
        released=open_hand.all(1)&(speed<.012)&(omega<.20)
        # Each milestone must persist for consecutive frames in its own stage.
        tests=torch.stack([left,left&free,left&right&free,right&open_hand[:,0]&free,
                           right&open_hand[:,0]&(lined|seated),
                           right&seated,seated&released],dim=1)
        achieved=tests[self.row,s]
        self.stable=torch.where(achieved,self.stable+1,0)
        required=torch.where(s==6,12,torch.where(s==3,6,3))
        advance=self.stable>=required
        contact_quality=(pad.amin(-1)/1.2).clamp(0,1)
        grip_progress=((q-.09)/.56).clamp(0,1)
        def approach(j):
            d=dist[:,j]
            return .35*torch.exp(-d/.055)+torch.exp(-d/.014)*(.35+.55*grip_progress[:,j])+.35*contact_quality[:,j]
        # Running best progress per stage, no per-step reward for holding still.
        ready=.68*torch.exp(-xy/.14)+.65*torch.exp(-xy/.022)+.45*torch.exp(-tilt/.006)
        near_slot=ready+torch.exp(-xy/.009)*torch.exp(-high.abs()/.055)
        progress=torch.stack([
            approach(0),left*(low/.035).clamp(0,1),
            left*(approach(1)+1.6*torch.exp(-dist[:,1]/.19)),
            right*(.85*(1-grip_progress[:,0])+.4*contact_quality[:,1]),
            right*near_slot,right*torch.exp(-xy/.008)*torch.exp(-high.abs()/.020)*2.,
            seated*(1-grip_progress[:,1])+self.stable.clamp_max(12)*.04],1)[self.row,s]
        gain=(progress-self.peak).clamp_min(0.)
        self.peak=torch.maximum(self.peak,progress)
        too_hard=((fixture-9.).clamp(0,20)+(belt-10.).clamp(0,20))*.002
        reward=gain+advance*self.fees[s]-cost-.003-too_hard
        # Only a deliberate dual grip may change possession. Loss before the
        # supported release cannot be rescued by landing in the socket by chance.
        slip=(((s==1)|(s==2))&~left)|(((s>=3)&(s<=5))&~right)
        self.lost=torch.where(slip,self.lost+1,0)
        dropped=(low<-.045)|(tilt>.084)|(self.lost>=4)
        missed=(s==0)&(self.module.data.root_pos_w[:,0]-self.origins[:,0]>.57)
        failed=dropped|missed|((self.timer>=self.limits[s])&~advance)
        success=(s==6)&advance&~failed
        reward+=torch.where(failed,-2.,0.)
        self.returns+=reward
        self.stage=s+advance.long()
        for arr in (self.peak,self.stable,self.lost,self.timer):
            arr.masked_fill_(advance,0)
        terminal=failed|success
        trunc=(self.age>=820)&~terminal
        done=terminal|trunc
        # Statistics are separated by reset mode, only mode 0 counts as full-chain.
        stat=torch.stack((done,self.mode,self.stage,self.returns,success),dim=-1)
        return reward,terminal,trunc,stat
