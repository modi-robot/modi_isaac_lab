"""One randomized complete episode per environment using a single frozen checkpoint."""
import argparse
import json
from pathlib import Path
import sys
import traceback
from isaaclab.app import AppLauncher

p=argparse.ArgumentParser()
p.add_argument('--weights',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
p.add_argument('--count',type=int,default=128)
p.add_argument('--seed',type=int,default=80321)
AppLauncher.add_app_launcher_args(p)
args=p.parse_args()
args.out.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
app=AppLauncher(args)
from isaaclab.sim import SimulationContext


def run():
    import torch
    from tasks.line.task import LineTask, PERIOD
    from agents.ball_ppo import PPO
    torch.manual_seed(args.seed)
    n=args.count
    env=LineTask(n,args.device,0)
    net=PPO(88,16,args.device,hidden=(256,192),normalize_obs=False)
    meta=net.load(args.weights)
    if meta['task']!='coarm7-conveyor-16-v1':
        raise RuntimeError('Incompatible weights')
    net.eval()
    env.restart(env.row,1.)
    trace=[]
    stop=torch.full_like(env.row,821)
    best=torch.zeros_like(env.row)
    slots=env.slot.tolist()
    speeds=env.belt_v[:,0].tolist()
    for t in range(1,821):
        action=net.act(env.observe(),deterministic=True)[0]
        r,term,trunc,stats=env.step(action)
        active=stop>t
        best=torch.where(active,env.stage,best)
        stop=torch.where(active&(term|trunc),t,stop)
        trace.append(torch.cat((env.robot.data.joint_pos,env.module.data.root_pos_w-env.origins,
                                env.module.data.root_quat_w,env.stage[:,None]),1))
        if (stop<=t).all():
            break
        env.restart((term|trunc).nonzero().flatten(),1.)
    # Include a deep-reaching example, with all 128 outcomes for context.
    example=int((best*1000+stop).argmax())
    steps=int(stop[example])
    observed=torch.stack(trace)[:steps,example].tolist()
    frames=[dict(t=round((k+1)*PERIOD,5),q=[row[:26]],p=[row[26:29]],r=[row[29:33]],
                 stage=int(row[33])) for k,row in enumerate(observed)]
    result=dict(iteration=meta['iteration'],train_steps=meta['train_steps'],seed=args.seed,episodes=n,
                reached=[int((best>=j).sum()) for j in range(1,8)],by_episode=best.tolist(),
                example=example,control_period=PERIOD)
    (args.out/'summary.json').write_text(json.dumps(result)+'\n')
    (args.out/'sample.json').write_text(json.dumps(dict(frames=frames,speed=speeds[example],
        slot=slots[example],names=env.robot.joint_names,iteration=meta['iteration'],example=example))+'\n')
    print('FROZEN',result,flush=True)


try:
    run()
except BaseException:
    traceback.print_exc()
    raise
finally:
    SimulationContext.clear_instance()
    app.app.close()
