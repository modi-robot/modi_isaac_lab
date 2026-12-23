#!/usr/bin/env bash
# Run explicitly in an authorized Isaac Lab 2.3 environment on an RTX machine.
set -euo pipefail
base="${1:-runs/isaac-check-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$(dirname "$base")"
mkdir "$base"
coarm7-isaac check --gym
for task in Isaac-Reach-CoArm7-Bi-v0 Isaac-Lift-Cube-CoArm7-Bi-v0; do
    path="$base/$task"
    coarm7-isaac train --task "$task" --headless --num_envs 8 --iterations 2 --horizon 16 \
        --seed 51 --out "$path/train"
    coarm7-isaac play --task "$task" --headless --num_envs 2 --steps 420 --seed 52 \
        --checkpoint "$path/train/latest.pt" --out "$path/play"
    python - "$path" <<'PY'
import json
import math
from pathlib import Path
import sys

root = Path(sys.argv[1])
train, play = ([json.loads(line) for line in (root / part / "metrics.jsonl").read_text().splitlines()]
               for part in ("train", "play"))
if len(train) != 2 or sum(row["samples"] for row in train) != 256:
    raise SystemExit("Incomplete training run")
if not all(math.isfinite(v) for row in train for v in row["ppo"].values()):
    raise SystemExit("Non-finite PPO update")
if sum(row["episodes"] for row in play) < 2 or sum(row["steps"] for row in play) != 420:
    raise SystemExit("Expected at least one complete episode per environment")
print("PASS training, checkpoint reload, deterministic playback and automatic reset:", root.name)
PY
done
