"""Train or replay a registered CoArm7 task with Isaac Lab 2.3 and local PPO."""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path

from ..registry import TASKS, load_config

FORMAT = "coarm7-bimanual-ppo-v1"


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("train", "play"))
    p.add_argument("--task", choices=TASKS, required=True)
    p.add_argument("--num_envs", "--num-envs", "--count", type=int)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--seed", type=int, default=43)
    p.add_argument("--out", type=Path, help="New output directory, defaults to runs/<task>/<mode>-<timestamp>")
    p.add_argument("--checkpoint", type=Path, help="Required for play, optional to resume a training run")
    p.add_argument("--iterations", "--max_iterations", type=int, help="Training updates (default 500)")
    p.add_argument("--horizon", type=int, help="Control steps per training update (default 32)")
    p.add_argument("--save-every", type=int, help="Numbered training checkpoints (default every 50 updates)")
    p.add_argument("--steps", type=int, help="Playback control steps per environment (default 500)")
    args = p.parse_args(argv)
    train = args.mode == "train"
    if train and args.steps is not None:
        p.error("--steps only applies to play")
    if not train and any(x is not None for x in (args.iterations, args.horizon, args.save_every)):
        p.error("--iterations, --horizon and --save-every only apply to train")
    if not train and args.checkpoint is None:
        p.error("play requires --checkpoint")
    if args.checkpoint is not None and not args.checkpoint.is_file():
        p.error(f"Missing checkpoint {args.checkpoint}")
    for name, default in (("num_envs", 64 if train else 1), ("iterations", 500),
                          ("horizon", 32), ("steps", 500), ("save_every", 50)):
        if getattr(args, name) is None:
            setattr(args, name, default)
        if getattr(args, name) < 1:
            p.error(f"{name} must be positive")
    if train and args.horizon * args.num_envs < 2:
        p.error("Need at least two samples for PPO")
    if args.seed < 0:
        p.error("Use an explicit nonnegative seed")
    if args.out is None:
        args.out = Path("runs") / args.task / (args.mode + datetime.now().strftime("-%Y%m%d-%H%M%S-%f"))
    if args.out.exists():
        p.error(f"Output already exists: {args.out}")
    return args


def run(args, app):
    import gymnasium as gym
    import torch
    from .. import tasks  # noqa: F401 - register after Kit startup
    from ..agents.lab_runner import policy, update_or_play

    cfg = load_config(gym.spec(args.task).kwargs["env_cfg_entry_point"])
    cfg.scene.num_envs, cfg.sim.device, cfg.seed = args.num_envs, args.device, args.seed
    training = args.mode == "train"
    torch.manual_seed(args.seed)
    env = gym.make(args.task, cfg=cfg)
    try:
        model = policy(cfg, args.device)
        model.train(training)
        iteration = samples = 0
        if args.checkpoint is not None:
            meta = model.load(args.checkpoint)
            if meta.get("format") != FORMAT or meta.get("task") != args.task:
                raise ValueError("Checkpoint from a different task or PPO version")
            iteration, samples = meta["iteration"], meta["samples"]
        obs = env.reset(seed=args.seed)[0]["policy"]
        if obs.shape != (args.num_envs, cfg.observation_space) or not torch.isfinite(obs).all():
            raise ValueError(f"Unexpected observation {obs.shape}")
        args.out.mkdir(parents=True, exist_ok=False)
        settings = dict(vars(args), dimensions=[cfg.observation_space, cfg.action_space],
                        dt=cfg.sim.dt * cfg.decimation, format=FORMAT)
        (args.out / "config.json").write_text(json.dumps(settings, indent=2, default=str) + "\n")
        print(f"{args.mode} {args.task} -> {args.out}", flush=True)
        blocks = args.iterations if training else math.ceil(args.steps/100)
        with (args.out / "metrics.jsonl").open("x", buffering=1) as stream:
            for i in range(blocks):
                steps = args.horizon if training else min(100, args.steps-100*i)
                obs, stats = update_or_play(env, model, obs, steps, training, app.is_running)
                if stats is None:
                    break
                if training:
                    iteration += 1
                    samples += stats["samples"]
                    meta = dict(format=FORMAT, task=args.task, iteration=iteration, samples=samples)
                    model.save(args.out / "latest.pt", meta)
                    if iteration % args.save_every == 0:
                        model.save(args.out / f"iter_{iteration:05d}.pt", meta)
                line = json.dumps(dict(iteration=iteration, mode=args.mode, **stats), allow_nan=False)
                print(line, flush=True)
                print(line, file=stream)
                if stats["steps"] < steps:
                    break
    finally:
        env.close()


def main():
    args = arguments()
    try:
        from isaaclab.app import AppLauncher
    except ImportError as exc:
        raise SystemExit("Activate the Isaac Lab 2.3 / Isaac Sim 5.1 environment first.") from exc
    launcher = AppLauncher(headless=args.headless, device=args.device)
    try:
        run(args, launcher.app)
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()
