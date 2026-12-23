import argparse,sys,time
from pathlib import Path
from isaaclab.app import AppLauncher

parser=argparse.ArgumentParser()
parser.add_argument('--count',type=int,default=256)
parser.add_argument('--out',default='var/ball/throw.pt')
AppLauncher.add_app_launcher_args(parser)
args=parser.parse_args()
launcher=AppLauncher(args)
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from isaaclab.sim import SimulationContext
try:
    import torch
    from tasks.ball.exchange import Exchange,ACT
    torch.manual_seed(61)
    a=Exchange(args.count,args.device,jitter=.0001)
    act=torch.rand((a.n,ACT),device=a.device)*2.-1.
    act[:8]=0.
    start=time.monotonic()
    metrics=a.rollout(act,trace=True)
    print('WALL',round(time.monotonic()-start,3))
    for name,t in metrics.items():
        print(name,'min mean max',t.float().min().item(),t.float().mean().item(),t.float().max().item())
    torch.save({**a.last,**metrics},args.out)
finally:
    SimulationContext.clear_instance()
    launcher.app.close()
