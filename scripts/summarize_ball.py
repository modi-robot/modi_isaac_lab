"""离线复核 .npz 轨迹。检查落点、手指闭合受阻、自由飞行与连续性。"""
import argparse
import json
from pathlib import Path

import numpy as np

def summarize(folder):
    logs = sorted(folder.glob('step_*.npz'))
    if not logs:
        raise ValueError('没有评估轨迹')
    keys = ('side','success','streak','fingers','p','v','q','goal')
    samples = {k:[] for k in keys}
    for index,path in enumerate(logs):
        if path.name!=f'step_{index:03d}.npz':
            raise ValueError('轨迹文件不连续')
        with np.load(path,allow_pickle=False) as data:
            for key in keys:
                samples[key].append(data[key])
    side,good,streak,fingers,p,v,q,goal = [np.stack(samples[k]) for k in keys]
    if not all(np.isfinite(a).all() for a in (p,v,q,goal,fingers)):
        raise ValueError('发现非有限值')
    # 时间维度依次为轮数、每轮 120 帧、并行环境编号。
    acceleration = np.diff(v,axis=1)/.009
    free = np.linalg.norm(acceleration-[0.,0.,-9.81],axis=-1)<.45
    flight = (np.lib.stride_tricks.sliding_window_view(free,5,axis=1).all(-1)
              & (p[:,3:-2,:,2]>1.057)).any(1)
    dist = np.linalg.norm(p[:,-14:]-goal[:,None,:,:],axis=-1)
    stable = (dist.max(1)<.016) & (np.linalg.norm(v[:,-14:],axis=-1).max(1)<.16)
    blocked = ((fingers>.21)&(fingers<.34)).all(-1)
    if not np.array_equal(good,flight & stable & blocked):
        raise ValueError('成功标签和物理判据不一致')
    if not np.array_equal(streak[0],good[0].astype(int)):
        raise ValueError('开局计数错误')
    if not np.array_equal(streak[1:],(streak[:-1]+1)*good[1:]) or (side[1:]==side[:-1]).any():
        raise ValueError('连续往返的计数或方向不一致')
    jump = np.linalg.norm(p[1:,0]-p[:-1,-1],axis=-1)[good[:-1]]
    if (jump>.02).any():
        raise ValueError('连续回传时球的位置出现跳变')
    stats = dict(envs=good.shape[1],steps=good.shape[0],attempts=good.size,
                 successes=int(good.sum()),success_rate=float(good.mean()),
                 in_flight=int(flight.sum()),longest=int(streak.max()),
                 all_passed=int(good.all(0).sum()),
                 first_pair=int(good[:2].all(0).sum()) if len(good)>1 else None,
                 return_successes=int((good[1:]&good[:-1]).sum()),
                 return_attempts=int(good[:-1].sum()),
                 max_ball_jump_mm=float(jump.max()*1000) if jump.size else None,
                 avg_grasp_error_mm=float(dist[:,-1][good].mean()*1000) if good.any() else None,
                 passes_by_step=good.sum(1).tolist())
    for i,name in enumerate(['left','right']):
        stats[name+'_throws']=int((side==i).sum())
        stats[name+'_catches_by_opposite']=int(good[side==i].sum())
    return stats

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    args=parser.parse_args()
    summary=json.dumps(summarize(args.folder),indent=2)
    print(summary)
    (args.folder/'summary.json').write_text(summary+'\n')
