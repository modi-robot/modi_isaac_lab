"""Open-loop physics diagnostics only. These commands are never imported by PPO."""
import argparse
import json
import sys
from pathlib import Path
from isaaclab.app import AppLauncher

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--frames',type=Path,required=True)
p.add_argument('--grasp-only',action='store_true')
p.add_argument('--speed',type=float,default=.035)
p.add_argument('--mismatch',type=float,default=0.)
p.add_argument('--check-gates',action='store_true',help='Offset half the sockets 10 mm for a negative control')
AppLauncher.add_app_launcher_args(p)
args=p.parse_args()
app=AppLauncher(args)
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from isaaclab.sim import SimulationContext

try:
    import torch
    from tasks.line.world import HERE,PERIOD
    from tasks.line.task import LineTask
    w=LineTask(8,args.device,0)
    mismatch=w.tensor([0.]*4+[.01]*4) if args.check_gates else args.mismatch
    w.reset(w.row,speed=args.speed,angle=.09,x=.35-args.speed*1.032,dx_slot=mismatch)
    final=torch.zeros(8,dtype=torch.long,device=w.device)
    done=final.bool()
    close=w.tensor([.678,.692,.71,.727,.74,.76,.785,.81])
    opened=w.tensor([.09]*8)
    def arm(key):
        return w.initial[key].flatten().tolist()
    if args.grasp_only:
        path={'approach':[arm('pick_up'),arm('pick')],'lift':[arm('pick'),arm('pick_up')]}
    else:
        path=json.loads((HERE/'demo.json').read_text())
    print('SHAPE',w.observe().shape,'FLOOR',w.slot[0].tolist())
    frames=[]
    def motion(name,steps,left,right):
        samples=w.tensor(path[name]) if name in path else None
        for t in range(1,steps+1):
            if samples is not None:
                u=t/steps
                u=u*u*(3-2*u)*(len(samples)-1)
                lower=min(int(u),len(samples)-2)
                q=samples[lower].lerp(samples[lower+1],u-lower).flatten()
                w.cmd[:,:7]=q[:7]
                w.cmd[:,8:15]=q[7:]
            for j,g in [(7,left),(15,right)]:
                w.cmd[:,j]+=(g-w.cmd[:,j]).clamp(-.032,.032)
            w.integrate()
            if args.check_gates:
                r,term,trunc,stats=w.score(w.returns*0)
                final.copy_(torch.where(done,final,w.stage))
                done.logical_or_(term|trunc)
                w.stage.clamp_max_(6)
            f,slot,belt=w.contact_forces()
            pos=w.module.data.root_pos_w-w.origins
            frames.append(dict(t=round((len(frames)+1)*PERIOD,5),phase=name,
                q=w.robot.data.joint_pos.tolist(),p=pos.tolist(),r=w.module.data.root_quat_w.tolist(),
                grip=f.amin(-1).tolist(),pad_max=f.amax(-1).tolist(),slot=slot.tolist(),belt=belt.tolist(),
                v=w.module.data.root_lin_vel_w.norm(dim=-1).tolist(),ends=w.ends().tolist()))
        print('STAGE',len(frames),name,'xyz_mm',(pos*1000).round().int().tolist(),
              'f',f.amin(-1).round().int().tolist(),flush=True)
    motion('approach',39,opened,opened)
    motion('grasp',27,close,opened)
    motion('lift',34,close,opened)
    if not args.grasp_only:
        motion('carry',150,close,opened)
        motion('receive',33,close,opened)
        motion('share',28,close,close)
        motion('handoff',25,opened,close)
        motion('retract',33,opened,close)
        motion('deliver',150,opened,close)
        motion('insert',41,opened,close)
        if args.check_gates:
            motion('settle',6,opened,close)
        motion('release',29,opened,opened)
    motion('check',20,opened if not args.grasp_only else close,opened)
    if args.check_gates:
        print('TEST_STAGES',final.tolist(),flush=True)
        if not ((final[:4]==7).all() and (final[4:]<7).all()):
            raise RuntimeError('Scoring test failed')
    args.frames.write_text(json.dumps(dict(names=w.robot.joint_names,period=PERIOD,speed=args.speed,
                                         dx_slot=args.mismatch,frames=frames))+'\n')
except BaseException:
    import traceback
    traceback.print_exc()
    raise
finally:
    SimulationContext.clear_instance()
    app.app.close()
