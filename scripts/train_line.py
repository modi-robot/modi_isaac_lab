"""Online PPO on independent conveyor cells. No trajectory data, no imported policy."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from isaaclab.app import AppLauncher

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--out',type=Path,required=True)
p.add_argument('--count',type=int,default=1024)
p.add_argument('--iterations',type=int,default=1500)
p.add_argument('--horizon',type=int,default=48)
p.add_argument('--seed',type=int,default=27260)
p.add_argument('--checkpoint',type=Path)
p.add_argument('--evaluate',action='store_true')
AppLauncher.add_app_launcher_args(p)
args=p.parse_args()
if args.count<8 or args.horizon<2 or args.iterations<1 or (args.evaluate and not args.checkpoint):
    p.error('Check count, horizon and iterations. Evaluation requires a checkpoint.')
args.out.mkdir(exist_ok=False,parents=True)
(args.out/'pid').write_text(str(os.getpid())+'\n')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
app=AppLauncher(args)
from isaaclab.sim import SimulationContext

VERSION='coarm7-conveyor-16-v1'


def summarize(events):
    done,mode,stage,ret,success=events.flatten(0,1).unbind(1)
    counts=[]
    for j in range(4):
        mask=(mode==j)&done.bool()
        counts.append(torch.stack([mask.sum(),ret[mask].sum(),*((mask&(stage>=k)).sum() for k in range(1,7)),
                                   (mask&success.bool()).sum()]))
    result={}
    for j,row in enumerate(torch.stack(counts).tolist()):
        first=[0,0,2,4][j]
        fields=['pinch','lift','shared','handoff','aligned','seated','success']
        result[['full','pick','transfer','insert'][j]]=dict(episodes=int(row[0]),reward_sum=round(row[1],4),
                        **dict(zip(fields[first:],map(int,row[2+first:]))))
    return result


def run():
    from agents.ball_ppo import PPO
    from tasks.line.task import LineTask, PERIOD
    torch.manual_seed(args.seed)
    n=0 if args.evaluate else args.count-args.count//8
    env=LineTask(args.count,args.device,n)
    net=PPO(88,16,args.device,hidden=(256,192),lr=.00024,init_std=.57,epochs=4,minibatches=8,
            gamma=.996,gae_lambda=.963,ent_coef=.00075,normalize_obs=False)
    offset,total=0,0
    if args.checkpoint:
        extra=net.load(args.checkpoint)
        if extra['task']!=VERSION:
            raise ValueError('Wrong policy type')
        offset,total=extra['iteration'],extra['train_steps']
    cfg=dict(task=VERSION,seed=args.seed,training=n,probe=args.count-n,
             dimensions=dict(joints=16,velocity=16,servo_error=16,previous=16,projections=24,actions=16),
             period_s=PERIOD,horizon=args.horizon,iterations=args.iterations,device=args.device,
             checkpoint=str(args.checkpoint) if args.checkpoint else None,evaluate=args.evaluate)
    (args.out/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    print('CONVEYOR',cfg,flush=True)
    if n and not args.checkpoint:
        net.save(args.out/'initial.pt',dict(**cfg,iteration=0,train_steps=0))
    init=[x.detach().clone() for x in net.actor.parameters()]
    def level(k):
        return 1. if args.evaluate else min(1.,k/1100.)
    env.restart(env.row,level(offset))
    obs=env.observe()
    assert obs.shape==(args.count,88) and torch.isfinite(obs).all()
    start=time.monotonic()
    with (args.out/'metrics.jsonl').open('x',buffering=1) as out:
        for k in range(offset+1,offset+args.iterations+1):
            events,batch=[],[]
            for _ in range(args.horizon):
                a_eval=net.act(obs[n:],deterministic=True)[0]
                if n:
                    a,lp,value=net.act(obs[:n])
                    action=torch.cat((a,a_eval))
                else:
                    action=a_eval
                reward,term,trunc,stats=env.step(action)
                events.append(stats)
                if n:
                    batch.append((obs[:n],a,lp,value,reward[:n],term[:n],trunc[:n],net.value(env.observe()[:n])))
                env.restart((term|trunc).nonzero().flatten(),level(k))
                obs=env.observe()
            events=torch.stack(events)
            train=summarize(events[:,:n]) if n else {}
            probe=summarize(events[:,n:])['full']
            info={}
            if n:
                if probe['success']:
                    net.save(args.out/'candidate.pt',dict(**cfg,iteration=k-1,train_steps=total))
                info=net.update(*(torch.stack(seq) for seq in zip(*batch)))
                with torch.no_grad():
                    net.log_std.clamp_(math.log(.10),math.log(.75))
                total+=n*args.horizon
            delta=sum((x.detach()-x0).square().sum() for x,x0 in zip(net.actor.parameters(),init)).sqrt()
            record=dict(iteration=k,train_steps=total,elapsed_s=round(time.monotonic()-start,2),
                        train=train,probe=probe,actor_l2=round(delta.item(),5),difficulty=round(level(k),5),**info)
            line=json.dumps(record,allow_nan=False)
            out.write(line+'\n')
            print('ITER',line,flush=True)
            stop=k==offset+args.iterations or (args.out/'STOP').exists()
            if n:
                extra=dict(**cfg,iteration=k,train_steps=total)
                if k==1 or k%10==0 or stop:
                    net.save(args.out/'latest.pt',extra)
                if k%100==0 or stop:
                    net.save(args.out/f'iter_{k:05d}.pt',extra)
            if stop:
                break
    (args.out/'finished.json').write_text(line+'\n')


try:
    import torch
    run()
except BaseException:
    import traceback
    traceback.print_exc()
    raise
finally:
    SimulationContext.clear_instance()
    app.app.close()
