"""Physics check only. No policy, datasets, optimizer or training."""
import argparse
import json
import sys
from pathlib import Path
from isaaclab.app import AppLauncher

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--frames',type=Path)
AppLauncher.add_app_launcher_args(p)
args=p.parse_args()
app=AppLauncher(args)
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from isaaclab.sim import SimulationContext

try:
    import torch
    from tasks.dimm.scene import DimmWorld,HERE,PERIOD
    w=DimmWorld(8,args.device)
    # Half of the sockets are deliberately moved 10 mm off axis for a negative control.
    shift=w.tensor([[0.,0.,0.]]*4+[[.01,0.,0.]]*4)
    w.reset_grasp(w.row,w.row*0,shift)
    close=w.tensor([.664,.676,.693,.715]*2)
    initial=w.cmd.clone()
    qdown=w.tensor(json.loads((HERE/'check_down.json').read_text())['q'])
    low=initial.clone()
    low[:,:7]=qdown[0]
    low[:,8:15]=qdown[1]
    print('DEVICE',w.device,'floor',(w.fixture.data.root_pos_w-w.origins)[:,0].tolist())
    frames=[]
    for k in range(110):
        a=min(1.,max(0.,(k-20)/45))
        f=a*a*(3.-2.*a)
        w.cmd=initial.lerp(low,f)
        w.cmd[:,7]=w.cmd[:,15]=close-((k-68)*.012 if k>68 else 0.)
        w.cmd[:,[7,15]]=w.cmd[:,[7,15]].clamp_min(.44)
        w.integrate()
        pads,bench=w.contacts()
        ends=w.ends()
        h=1000*(ends[:,:,2].mean(-1)-.590)
        if k in (0,5,19,45,65,74,90,109):
            print('CHECK',k,'height_mm',h.mul(10).round().div(10).tolist(),
                  '4pads_N',pads.amin((1,2)).mul(100).round().div(100).tolist(),
                  'support_N',bench.mul(100).round().div(100).tolist(),flush=True)
        if args.frames:
            frames.append(dict(t=round((k+1)*PERIOD,5),q=w.robot.data.joint_pos[:,w.read].tolist(),
                joints=w.robot.joint_names,full=w.robot.data.joint_pos.tolist(),
                p=(w.module.data.root_pos_w-w.origins).tolist(),rot=w.module.data.root_quat_w.tolist(),
                pad_min=pads.amin((1,2)).tolist(),fixture=bench.tolist(),
                pad_max=pads.amax((1,2)).tolist(),
                v=w.module.data.root_lin_vel_w.norm(dim=-1).tolist(),ends=ends.tolist()))
    if args.frames:
        args.frames.write_text(json.dumps(frames)+'\n')
finally:
    SimulationContext.clear_instance()
    app.app.close()
