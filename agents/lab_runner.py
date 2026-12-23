"""PPO rollout collection for Isaac Lab 2.3's auto-reset vector environments."""
import torch

from .ball_ppo import PPO


def policy(cfg, device):
    return PPO(cfg.observation_space, cfg.action_space, device, hidden=(256, 128),
               normalize_obs=False, init_std=.5, epochs=4, minibatches=4,
               lr=.0003, gamma=.99, gae_lambda=.95, ent_coef=.001)


def update_or_play(env, model, obs, steps, training, running):
    """Return a new observation and aggregated episode statistics for one rollout."""
    batch, events, stats = [], [], []
    for _ in range(steps):
        if not running():
            break
        action, logp, value = model.act(obs, deterministic=not training)
        result, reward, terminated, truncated, extra = env.step(action)
        # Lab reuses its done buffers every tick. Retain independent samples for GAE.
        # Always bootstrap from the last real observation, never the auto-reset one.
        if training:
            next_value = model.value(extra["terminal_observation"])
            batch.append((obs, action, logp, value, reward.clone(), terminated.clone(),
                          truncated.clone(), next_value))
        obs = result["policy"]
        events.append(torch.stack((reward, extra["success"], extra["failure"], truncated), -1))
        stats.append(torch.stack(list(extra["metrics"].values()), -1).float())
    if not events:
        return obs, None
    counts = torch.stack(events).sum((0, 1))
    reward_sum, success, failure, timeout = counts.tolist()
    episodes = int(success + failure + timeout)
    metrics = dict(
        steps=len(events), samples=len(events)*obs.shape[0], reward=reward_sum/(len(events)*obs.shape[0]),
        episodes=episodes, successes=int(success), failures=int(failure), timeouts=int(timeout),
        success_rate=success/episodes if episodes else None,
        state_mean=dict(zip(extra["metrics"], torch.stack(stats).mean((0, 1)).tolist())))
    if training:
        metrics["ppo"] = model.update(*(torch.stack(values) for values in zip(*batch)))
    return obs, metrics
