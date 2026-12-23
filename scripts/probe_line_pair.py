"""Two free parts on the same belt. Independent probe, no policy training."""
import argparse
import json
from pathlib import Path
import sys
import traceback
from isaaclab.app import AppLauncher

p=argparse.ArgumentParser()
p.add_argument('--frames',required=True,type=Path)
p.add_argument('--slot2',type=float,default=.29)
AppLauncher.add_app_launcher_args(p)
args=p.parse_args()
app=AppLauncher(args)
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from isaaclab.sim import SimulationContext


def run():
    import torch
    import isaaclab.sim as sim
    from isaaclab.utils import configclass
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.sensors import ContactSensorCfg
    from isaacsim.core.utils import prims
    from tasks.line.world import LineCfg,LineWorld,HERE,PERIOD,FINGERS
    from tasks.dimm.scene import box,GRAPHITE,IVORY,STEEL

    gap=.35-args.slot2
    @sim.clone
    def double_fixture(prim_path,cfg,translation=None,orientation=None,**kwargs):
        root=prims.create_prim(prim_path,prim_type='Xform',translation=translation,orientation=orientation)
        for n,x in enumerate((0.,-gap)):
            base=prim_path+f'/slot_{n}_'
            box(base+'base',(x,0.,-.003),(.036,.190,.006),GRAPHITE)
            for sign,label in ((-1,'a'),(1,'b')):
                box(base+'side_'+label,(x+sign*.015,0.,.007),(.006,.178,.014),GRAPHITE)
                box(base+'end_'+label,(x,sign*.092,.007),(.036,.006,.014),IVORY)
        for sign,label in ((-1,'a'),(1,'b')):
            box(prim_path+'/post_'+label,(-gap/2,sign*.096,-.299),(.068,.063,.544),STEEL)
        box(prim_path+'/deck',(-gap/2,0.,-.0165),(.13,.34,.021),STEEL)
        box(prim_path+'/base',(-gap/2,0.,-.5805),(.13,.34,.019),GRAPHITE)
        sim.define_rigid_body_properties(prim_path,cfg.rigid_props)
        return root

    @configclass
    class PairCfg(LineCfg):
        fixture=RigidObjectCfg(prim_path='{ENV_REGEX_NS}/Fixture',
            spawn=sim.RigidObjectSpawnerCfg(func=double_fixture,
                 rigid_props=sim.RigidBodyPropertiesCfg(kinematic_enabled=True,disable_gravity=True)),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(.35,-.26,.59)))
        second=LineCfg(num_envs=1,env_spacing=3.).module.replace(prim_path='{ENV_REGEX_NS}/Second',
              init_state=RigidObjectCfg.InitialStateCfg(pos=(.19,.26,.6201)))
        touch2=ContactSensorCfg(prim_path='{ENV_REGEX_NS}/Second',
                       filter_prim_paths_expr=FINGERS+['{ENV_REGEX_NS}/Fixture','{ENV_REGEX_NS}/Belt'])

    w=LineWorld(4,args.device,PairCfg)
    speed=.016
    w.reset(w.row,speed=speed,x=.35-speed*1.03,angle=.09)
    initial=w.scene['second'].data.default_root_state.clone()
    # The second part travels during the entire first cycle.
    initial[:,0]=.35-speed*(1.03+519*PERIOD)
    initial[:,:3]+=w.origins
    initial[:,7]=speed
    w.scene['second'].write_root_state_to_sim(initial)
    first=json.loads((HERE/'demo.json').read_text())
    second=json.loads((HERE/'second.json').read_text())
    opened=w.tensor([.09]*4)
    close=w.tensor([.680,.692,.708,.720])
    frames=[]
    def segment(label,n,left=None,right=None,gl=False,gr=False):
        samples=[w.tensor(z) if z is not None else None for z in (left,right)]
        for k in range(1,n+1):
            for j,tr in enumerate(samples):
                if tr is None:
                    continue
                u=k/n
                u=u*u*(3-2*u)*(len(tr)-1)
                a=min(int(u),len(tr)-2)
                pair=tr[a].lerp(tr[a+1],u-a).flatten()
                w.cmd[:,j*8:j*8+7]=pair[j*7:j*7+7]
            for j,g in [(7,gl),(15,gr)]:
                w.cmd[:,j]+=((close if g else opened)-w.cmd[:,j]).clamp(-.032,.032)
            w.integrate()
            parts=[]
            for body,sensor in [('module','touch'),('second','touch2')]:
                dat=w.scene[body].data
                f=w.scene[sensor].data.force_matrix_w[:,0].norm(dim=-1)
                parts.append(dict(p=(dat.root_pos_w-w.origins).tolist(),r=dat.root_quat_w.tolist(),
                                  grip=f[:,:8].reshape(w.n,2,2,2).amax(-1).amin(-1).tolist(),
                                  support=f[:,8:].tolist(),speed=dat.root_lin_vel_w.norm(dim=1).tolist()))
            frames.append(dict(phase=label,q=w.robot.data.joint_pos.tolist(),parts=parts,
                               t=round((len(frames)+1)*PERIOD,5)))
        print('PARTS',len(frames),label,[(w.tensor(o['p'])*1000).round().int().tolist() for o in parts],flush=True)
    def shared(n):
        segment('receive'+n,33,right=first['receive'],gl=True)
        segment('share'+n,28,gl=True,gr=True)
        segment('handoff'+n,25,gr=True)
        segment('retract'+n,33,left=first['retract'],gr=True)
    segment('approach1',39,left=first['approach'])
    segment('grasp1',27,gl=True)
    segment('lift1',34,left=first['lift'],gl=True)
    segment('carry1',150,left=first['carry'],gl=True)
    shared('1')
    segment('parallel1',150,left=second['returnL'],right=first['deliver'],gr=True)
    segment('approach2',39,left=first['approach'],right=first['insert'],gr=True)
    segment('grasp2',27,gl=True)
    segment('lift2',34,left=first['lift'],right=first['insert'][::-1],gl=True)
    segment('carry2',150,left=first['carry'],right=second['returnR'],gl=True)
    shared('2')
    segment('deliver2',150,right=second['deliver'],gr=True)
    segment('insert2',41,right=second['insert'],gr=True)
    segment('settle2',4,gr=True)
    opened=w.tensor([.43]*4)
    segment('release2',29)
    segment('check',19,right=second['insert'][::-1])
    segment('end',20)
    args.frames.write_text(json.dumps(dict(frames=frames,names=w.robot.joint_names,
                                        speed=speed,slot2=args.slot2))+'\n')
try:
    run()
except BaseException:
    traceback.print_exc()
    raise
finally:
    SimulationContext.clear_instance()
    app.app.close()
