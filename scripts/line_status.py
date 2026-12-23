"""Read-only statistics for full episodes and partial skills."""
import argparse
from pathlib import Path
import json

p=argparse.ArgumentParser()
p.add_argument('run',type=Path)
p.add_argument('--window',type=int,default=0,help='Last N iterations, default all')
a=p.parse_args()
items=[]
with (a.run/'metrics.jsonl').open() as f:
    for line in f:
        if line.endswith('\n'):
            items.append(json.loads(line))
if not items:
    raise SystemExit('Waiting for the first rollout.')
items=items[-a.window:]
k=items[-1]
print('iteration',k['iteration'],'train_steps',k['train_steps'],'seconds',k['elapsed_s'],'actor_l2',k['actor_l2'])
for group in ['full','pick','transfer','insert','probe']:
    counts={}
    for row in items:
        data=row['probe'] if group=='probe' else row['train'].get(group,{})
        for key,value in data.items():
            counts[key]=counts.get(key,0)+value
    if not counts:
        continue
    reward=counts.pop('reward_sum')
    print(group,counts,'mean_reward',round(reward/counts['episodes'],3) if counts['episodes'] else '-')
print('Only full and probe start above a moving part. Probe uses changing weights during training.')
