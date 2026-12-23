"""Verify random starts, real pad contacts and 16 independent command channels."""
import argparse
from pathlib import Path
import sys
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument('--count', type=int, default=128)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
launcher = AppLauncher(args)
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from isaaclab.sim import SimulationContext
try:
    import torch
    from tasks.free_pass.world import World
    torch.manual_seed(744)
    w = World(args.count,args.device)
    w.reset(w.row,len(w.starts))
    print('START',w.observe().shape, w.expand, w.read)
    for i in range(16):
        contact = w.drive(w.zeros(16))
        if i in [0,2,6,15]:
            hand = w.hands()[0][w.row,w.source]
            d = (hand-w.ball.data.root_pos_w).norm(dim=-1)
            f = w.pads()
            good = f[w.row,w.source].amin(-1)>.01
            print('CONTACT',i,'mean/max error',d.mean().item(),d.max().item(),
                  'pad pair',good.sum().item(),'other',f[w.row,1-w.source].amax().item(),
                  'net',contact.sum().item(), 'grip',w.robot.data.joint_pos[:,w.read][w.row,w.source*8+7].mean().item(),
                  'first',f[0].tolist(), 'box',w.box()[0].tolist())
    init = w.cmd.clone()
    action = torch.eye(16,device=w.device)[w.row%16]
    w.drive(action)
    print('INDIVIDUAL MOTOR TEST',(w.cmd-init)[:16].diag().tolist(),
          'cross effect', ((w.cmd-init)*(1-action)).abs().max().item())
finally:
    SimulationContext.clear_instance()
    launcher.app.close()
