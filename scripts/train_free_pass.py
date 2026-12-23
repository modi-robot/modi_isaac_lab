"""From-scratch CoArm7 throws. Training, live deterministic probes and offline tests."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out',type=Path,required=True)
parser.add_argument('--count',type=int,default=1024)
parser.add_argument('--iterations',type=int,default=2000)
parser.add_argument('--horizon',type=int,default=48)
parser.add_argument('--seed',type=int,default=34018)
parser.add_argument('--checkpoint',type=Path,help='Explicitly resume a free-pass run or evaluate it')
parser.add_argument('--evaluate',action='store_true',help='No learning. Use all 128 reset configurations.')
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.count<8 or args.iterations<1 or args.horizon<2 or (args.evaluate and not args.checkpoint):
    parser.error('Check count >= 8, positive iterations, horizon >= 2 and evaluation checkpoint.')
args.out.mkdir(exist_ok=False,parents=True)
(args.out/'pid').write_text(str(os.getpid())+'\n')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
launcher = AppLauncher(args)
from isaaclab.sim import SimulationContext

VERSION = 'coarm7-free-16-v2'


def run():
    import torch
    from agents.ball_ppo import PPO
    from tasks.free_pass.task import PassTask, PERIOD
    torch.manual_seed(args.seed)
    n_train = 0 if args.evaluate else args.count-args.count//8
    env = PassTask(args.count,args.device)
    net = PPO(78,16,args.device,hidden=(256,128),init_std=.62,normalize_obs=False,
              gamma=.99,gae_lambda=.95,lr=.00026,epochs=4,minibatches=8,ent_coef=.0008)
    offset, total = 0, 0
    if args.checkpoint:
        extra = net.load(args.checkpoint)
        if extra['task']!=VERSION:
            raise ValueError('Incompatible task')
        offset, total = extra['iteration'], extra['train_steps']
    meta = dict(task=VERSION,seed=args.seed,training=n_train,probe=args.count-n_train,
                obs_dim=78,act_dim=16,period_s=PERIOD,horizon=args.horizon,
                iterations=args.iterations,device=args.device,evaluate=args.evaluate,
                checkpoint=str(args.checkpoint) if args.checkpoint else None)
    (args.out/'config.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('FREE_PASS',meta,flush=True)
    if not args.evaluate and not args.checkpoint:
        net.save(args.out/'initial.pt',dict(**meta,iteration=0,train_steps=0))
    base = [x.detach().clone() for x in net.actor.parameters()]
    def starts(k):
        if args.evaluate:
            return len(env.starts)
        return min(len(env.starts),4*2**min(k//300,5))

    def summary(s):
        stats = s.flatten(0,1)
        if not len(stats):
            return dict(episodes=0,throws=0,near=0,caught=0,cycles=0,longest=0,reward_sum=0.)
        sums = stats.sum(dim=0)
        sums[5] = stats[:,5].max()
        a,b,c,d,e,f,g = sums.tolist()
        return dict(episodes=int(a),throws=int(b),near=int(c),caught=int(d),
                    cycles=int(e),longest=int(f),reward_sum=round(g,5))

    env.reset(env.row,starts(offset))
    obs = env.observe()
    start = time.monotonic()
    best = None
    with (args.out/'metrics.jsonl').open('x',buffering=1) as log:
        for k in range(offset+1,offset+args.iterations+1):
            batch, events = [], []
            for _ in range(args.horizon):
                if n_train:
                    a, lp, value = net.act(obs[:n_train])
                    policy = net.act(obs[n_train:], deterministic=True)[0]
                    action = torch.cat((a,policy))
                else:
                    action = net.act(obs,deterministic=True)[0]
                r,term,trunc,stats = env.step(action)
                events.append(stats)
                if n_train:
                    v_next = net.value(env.observe()[:n_train])
                    batch.append((obs[:n_train],a,lp,value,r[:n_train],term[:n_train],
                                  trunc[:n_train],v_next))
                ids = (term|trunc).nonzero().flatten()
                env.reset(ids,starts(k))
                obs = env.observe()
            events = torch.stack(events)
            train, probe = summary(events[:,:n_train]),summary(events[:,n_train:])
            info = {}
            if n_train:
                # The live probe is diagnostic only, it may span successive policies.
                # Keep the weights from before optimization for frozen re-testing.
                attempts = max(1,probe['episodes'])
                score = (probe['cycles']/attempts,probe['longest'],probe['caught']/attempts)
                if probe['caught'] and (best is None or score>best):
                    best = score
                    net.save(args.out/'candidate.pt',dict(**meta,iteration=k-1,train_steps=total))
                info = net.update(*(torch.stack(seq) for seq in zip(*batch)))
                with torch.no_grad():
                    net.log_std.clamp_(math.log(.12),math.log(.82))
                total += n_train*args.horizon
            delta = sum((p.detach()-q).square().sum() for p,q in zip(net.actor.parameters(),base)).sqrt()
            record = dict(iteration=k,train_steps=total,elapsed_s=round(time.monotonic()-start,3),
                          train=train,probe=probe,actor_l2_change=delta.item(),
                          starts=starts(k),**info)
            line = json.dumps(record,allow_nan=False)
            print('ITER',line,flush=True)
            log.write(line+'\n')
            stop = (args.out/'STOP').exists() or k==offset+args.iterations
            if n_train:
                state = dict(**meta, iteration=k,train_steps=total)
                if k%10==0 or k==1 or stop:
                    net.save(args.out/'latest.pt',state)
                if k%100==0 or stop:
                    net.save(args.out/('iter_%05d.pt'%k),state)
            if stop:
                break
    (args.out/'finished.json').write_text(line+'\n')


try:
    run()
finally:
    SimulationContext.clear_instance()
    launcher.app.close()
