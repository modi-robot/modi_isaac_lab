"""并行训练双臂往返传球。各环境有自己的机器人、球、连续传球计数和重置条件。"""
import argparse
import json
from pathlib import Path
import sys
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--count',type=int,default=512)
parser.add_argument('--iterations',type=int,default=60)
parser.add_argument('--seed',type=int,default=82)
parser.add_argument('--out', type=Path, required=True)
parser.add_argument('--resume',type=Path)
parser.add_argument('--jitter',type=float,default=.0003)
parser.add_argument('--eval',action='store_true')
parser.add_argument('--watch',action='store_true',help='打开一套 Isaac Lab 场景，实时执行策略')
parser.add_argument('--wide',action='store_true',help='观看时用全景显示两条机械臂、底座和球')
parser.add_argument('--trace-limit',type=int,help='仅保存前 N 次动作的逐帧轨迹，汇总指标持续写入')
parser.add_argument('--reference',action='store_true')
parser.add_argument('--center',action='store_true',help='接球后减少落点偏差，优化连续回传')
parser.add_argument('--wrist',action='store_true',help='放大仿真腕关节 7 的微小稳态角偏差')
parser.add_argument('--mask-wrist',action='store_true',help='仅复测时将 J7 偏差设为零，对照敏感性')
AppLauncher.add_app_launcher_args(parser)
args=parser.parse_args()
if args.watch:
    args.count=1
    args.eval=True
    args.headless=False
    args.kit_args += ' --/app/window/hideUi=true'
    if args.wide:
        args.width,args.height=1176,882
        args.window_width,args.window_height=args.width,args.height
        args.kit_args += (' --/app/window/center=false --/app/window/x=87 --/app/window/y=55'
                          ' --/app/window/width=1176 --/app/window/height=882')
    else:
        args.kit_args += ' --/app/window/width=900 --/app/window/height=600'
if args.wide and not args.watch:
    parser.error('--wide 仅用于 --watch')
if args.trace_limit is not None and args.trace_limit<0:
    parser.error('--trace-limit 不能为负')
if (args.count<8 and not args.watch) or args.iterations<1 or (args.eval and not (args.resume or args.reference)):
    parser.error('至少 8 个环境，评估需指定 --resume 或 --reference')
if (args.mask_wrist or args.reference) and not args.eval:
    parser.error('关节屏蔽和参考动作只适用于评估')
args.out.mkdir(exist_ok=False,parents=True)
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
launcher=AppLauncher(args)
from isaaclab.sim import SimulationContext


def run():
    import torch
    from tasks.ball.exchange import Exchange, ACT
    from agents.ball_ppo import PPO
    torch.manual_seed(args.seed)
    a = Exchange(args.count,args.device,args.jitter)
    if args.watch:
        import isaaclab.sim as sim
        light=sim.DomeLightCfg(intensity=750.)
        light.func('/World/Sky',light)
        if args.wide:
            # 地面仅用于衬托轮廓，不挂载碰撞和刚体组件。
            floor=sim.CuboidCfg(size=(60.,60.,.02),visual_material=sim.PreviewSurfaceCfg(
                diffuse_color=(.042,.068,.104),roughness=.8))
            floor.func('/World/Backdrop',floor,translation=(0.,0.,-.012))
            a.sim.set_camera_view([1.44,0.,1.33],[.17,0.,.637])
        else:
            a.sim.set_camera_view([-.49,0.,1.37],[.36,0.,.97])
        a.watch=True
    train_n = 0 if args.eval else 3*args.count//4
    test = slice(train_n,None)
    rows=a.idx[:,None]

    def observation():
        # 统一成抛球一侧的关节坐标，左右共用一个策略，不使用仿真球位。
        q=a.robot.data.joint_pos
        sign=1.-2.*a.side[:,None]
        joints=q[rows,a.joints[a.side]]*sign
        grip=q[rows,a.grips[a.side]]
        features=((joints-a.rest[0])*20.).clamp(-1,1)
        if wrist:
            features[:,6]=((joints[:,6]-a.rest[0,6])*120000.).clamp(-2.,2.)
        if args.mask_wrist:
            features[:,6]=0.
        return torch.cat((torch.ones_like(sign),features,
                          grip.mean(dim=1,keepdim=True)-.25),dim=1)

    wrist=args.wrist
    ppo=PPO(observation().shape[1],ACT,args.device,lr=.002,gamma=.85,epochs=4,
            minibatches=4,init_std=.43,learn_std=False,ent_coef=0.,hidden=(64,64),
            normalize_obs=False)
    if args.resume:
        extra=ppo.load(args.resume)
        print('LOAD',extra,flush=True)
        if extra.get('wrist'):
            wrist=True
        elif wrist:
            with torch.no_grad():
                ppo.actor[0].weight[:,7].zero_()
                ppo.critic[0].weight[:,7].zero_()
    if args.center:
        for group in ppo.optimizer.param_groups:
            group['lr']=.00025
    scores=[]
    best=-1.
    started=time.monotonic()
    print('TRAIN',args.count,train_n,'device',args.device,'eval',args.eval, flush=True)
    for i in range(args.iterations):
        if not launcher.app.is_running():
            raise RuntimeError('仿真提前退出')
        obs=observation()
        if not args.eval:
            sigma=.43*(.035/.43)**min(1.,i/(args.iterations*.83))
            if args.center:
                sigma=.070*(.019/.070)**min(1.,i/(args.iterations*.80))
            with torch.no_grad():
                ppo.log_std.fill_(float(torch.tensor(sigma).log()))
        act,logp,val=ppo.act(obs)
        act[test]=ppo.act(obs[test],deterministic=True)[0]
        if args.reference:
            act.zero_()
        old_side=a.side.clone()
        old_streak=a.streak.clone()
        trace=args.eval and (args.trace_limit is None or i<args.trace_limit)
        m=a.rollout(act,trace=trace)
        good=m['success']
        a.streak=torch.where(good,a.streak+1,0)
        a.side=1-a.side
        # 接近对侧掌心并停住优于仅仅飞过，连续回传另有奖励。
        reward=(.25*m['flight'].float()+torch.exp(-m['near']/.04)
                +.65*torch.exp(-m['hold_dist']/.03)
                +good.float()*(2.+.5*old_streak.clamp_max(2).float())-.015*act.square().mean(1))
        if args.center:
            # 第一轮实测向负 X 漂移，给下一次反抛预留 2 mm 余量。球位只用于奖励和验收。
            centered=torch.exp(-((m['landing_x']-.002)/.005).square())
            reward+=good.float()*(2.*centered+.25*old_streak.clamp_max(6).float())
        if not torch.isfinite(reward).all():
            raise FloatingPointError('奖励非法')
        def rate(x):
            return round(x.float().mean().item(),5)
        test_good=good[test]
        previous=old_streak[test]>0
        record=dict(iteration=i+1,elapsed=round(time.monotonic()-started,2),wrist=wrist,masked=args.mask_wrist,
                    train_success=rate(good[:train_n]) if train_n else None,
                    reward=rate(reward), flight=rate(m['flight'][test]), success=rate(test_good),
                    passes=int(test_good.sum()), attempts=len(test_good),
                    returns=int((test_good & previous).sum()),return_attempts=int(previous.sum()),
                    longest=int(a.streak[test].max()), left=int((test_good & (old_side[test]==0)).sum()),
                    left_attempts=int((old_side[test]==0).sum()), near_mm=rate(m['near'][test]*1e3),
                    long_chain=int((a.streak[test]>=6).sum()),
                    offset_mm=rate(m['landing_x'][test][test_good]*1e3) if test_good.any() else None)
        if trace:
            import numpy as np
            np.savez_compressed(args.out/f'step_{i:03d}.npz',
                **{k:(x.cpu().numpy() if torch.is_tensor(x) else x) for k,x in a.last.items()},
                success=good.cpu().numpy(), streak=a.streak.cpu().numpy())
        elif not args.eval:
            scores.append(record['success']+.3*record['returns']/len(test_good))
            record['action']=[round(f,4) for f in act[test].mean(0).tolist()]
            if i>=min(4,args.iterations-1) and scores[-1]>best:
                ppo.save(args.out/'best.pt',record)
                best=scores[-1]
            inputs=(obs,act,logp,val,reward,~good,torch.zeros_like(good),ppo.value(observation()))
            metrics=ppo.update(*(x[:train_n].unsqueeze(0) for x in inputs))
            record['std']=round(metrics['std'],5)
            record['kl']=round(metrics['approx_kl'],5)
            ppo.save(args.out/'latest.pt',record)
            if (i+1)%10==0:
                ppo.save(args.out/f'iter_{i+1:03d}.pt',record)
        with (args.out/'log.jsonl').open('a') as f:
            print(json.dumps(record),file=f)
        print('STEP',json.dumps(record),flush=True)
        # 成功一侧直接从接球的实测状态抛回。只有失败环境重新放球。
        failed=a.idx[~good]
        a.reset(failed,a.side,args.jitter)
    print('DONE',args.out, flush=True)


try:
    run()
finally:
    SimulationContext.clear_instance()
    launcher.app.close()
