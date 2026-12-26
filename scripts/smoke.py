"""Start one registered task and check finite observations and rewards."""

import argparse

import gymnasium as gym
import torch
from isaaclab.app import add_launcher_args, launch_simulation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="Isaac-Reach-CoArm7-Pedestal-v0")
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--backend", choices=("newton_mjwarp", "isaacsim_physx"), default="newton_mjwarp")
    add_launcher_args(parser)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    from isaaclab_tasks.utils import parse_env_cfg

    import modi_isaac_lab  # noqa: F401

    cfg = parse_env_cfg(args.task, device=args.device, num_envs=2, overrides=["physics=" + args.backend])
    cfg.seed = 42
    with launch_simulation(cfg.sim, args):
        env = gym.make(args.task, cfg=cfg)
        try:
            env.reset()
            action = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
            resets = 0
            for _ in range(args.steps):
                obs, reward, done, timeout, _ = env.step(action)
                resets += int((done | timeout).sum())
                if not torch.isfinite(obs["policy"]).all() or not torch.isfinite(reward).all():
                    raise FloatingPointError(args.task)
            print(
                args.task, "steps", args.steps, "action", action.shape, "policy", obs["policy"].shape, "resets", resets
            )
        finally:
            env.close()


if __name__ == "__main__":
    main()
