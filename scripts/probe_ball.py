"""在多台独立机器人上测量自由球的落点与真实关节和掌心位置。"""
import argparse
from pathlib import Path
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument('--count', type=int, default=32)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
launcher = AppLauncher(args)
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from isaaclab.sim import SimulationContext
try:
    import torch
    from tasks.ball.lab_scene import Arena, HOLD
    a = Arena(args.count,args.device)
    side = a.idx%2
    a.reset(a.idx,side)
    cmd=a.command
    cmd[a.idx[:,None],a.grips[side]]=HOLD
    print('ENV',a.n,'PALM',a.palm,'HOME',a.targets)
    for i in range(201):
        a.step(cmd)
        if i in (0,1,5,15,40,80,120,200):
            left=a.idx[:1]
            p=a.palms()[a.idx,side]
            print(i,'palm',p[0].tolist(),'ball',a.pos()[0].tolist(),'max dist',(a.pos()-p).norm(dim=-1).max().item())
            print('grip',a.robot.data.joint_pos[0,a.grips[0]].tolist(),'V',a.vel()[0].tolist())
finally:
    SimulationContext.clear_instance()
    launcher.app.close()
