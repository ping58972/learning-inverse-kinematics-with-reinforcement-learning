"""A small CPU PPO implementation for bounded continuous actions."""

from dataclasses import dataclass
from typing import Callable

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal


def mlp(input_size, hidden_size, output_size, output_gain):
    layers = [
        nn.Linear(input_size, hidden_size), nn.Tanh(),
        nn.Linear(hidden_size, hidden_size), nn.Tanh(),
        nn.Linear(hidden_size, output_size),
    ]
    for layer, gain in zip(layers[::2], (2**0.5, 2**0.5, output_gain)):
        nn.init.orthogonal_(layer.weight, gain)
        nn.init.zeros_(layer.bias)
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, observation_size, action_size, hidden_size):
        super().__init__()
        self.actor = mlp(observation_size, hidden_size, action_size, 0.01)
        self.critic = mlp(observation_size, hidden_size, 1, 1.0)
        self.log_scale = nn.Parameter(torch.full((action_size,), -0.5))

    def distribution(self, observations):
        return Normal(self.actor(observations), self.log_scale.clamp(-4, 1).exp())

    def value(self, observations):
        return self.critic(observations).squeeze(-1)

    @torch.no_grad()
    def action(self, observation):
        return torch.tanh(self.actor(as_tensor(observation))).numpy()


def as_tensor(value):
    return torch.as_tensor(value, dtype=torch.float32)


@dataclass(frozen=True)
class Config:
    workers: int = 8
    horizon: int = 256
    epochs: int = 8
    batch_size: int = 256
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2

    def __post_init__(self):
        if min(self.workers, self.horizon, self.epochs, self.batch_size) < 1:
            raise ValueError("Workers, horizon, epochs and batch size must be positive")


def train(
    agent: ActorCritic,
    make_env: Callable[[], gym.Env],
    steps: int,
    seed: int,
    config: Config,
    on_update=None,
):
    """Update the agent in place and return one metrics row per rollout."""
    if steps < 1:
        raise ValueError("Training steps must be positive")
    environments = [make_env() for _ in range(config.workers)]
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.Adam(agent.parameters(), lr=config.learning_rate, eps=1e-5)
    completed = []
    episode_return = np.zeros(config.workers)
    history = []
    collected = 0
    try:
        observations = np.stack([e.reset(seed=seed + i)[0] for i, e in enumerate(environments)])
        while collected < steps:
            rollout_size = min(config.horizon, (steps - collected + config.workers - 1) // config.workers)
            batch = []
            for _ in range(rollout_size):
                obs = as_tensor(observations)
                with torch.no_grad():
                    distribution = agent.distribution(obs)
                    latent = distribution.sample()
                    log_prob = distribution.log_prob(latent).sum(-1)
                    value = agent.value(obs)
                transitions = [
                    environment.step(action)
                    for environment, action in zip(environments, torch.tanh(latent).numpy())
                ]
                next_obs, rewards, terminated, truncated, _ = zip(*transitions)
                rewards = np.asarray(rewards, dtype=np.float32)
                terminated = np.asarray(terminated)
                ended = terminated | np.asarray(truncated)
                with torch.no_grad():
                    # A time limit still bootstraps from the final observation.
                    next_value = agent.value(as_tensor(np.stack(next_obs))) * torch.from_numpy(~terminated)
                batch.append((obs, latent, log_prob, value, as_tensor(rewards), next_value, torch.from_numpy(~ended)))
                episode_return += rewards
                observations = np.stack(next_obs)
                for j in np.flatnonzero(ended):
                    completed.append(float(episode_return[j]))
                    episode_return[j] = 0
                    observations[j] = environments[j].reset()[0]
            obs, latent, old_log_prob, value, reward, next_value, continue_episode = map(torch.stack, zip(*batch))
            advantages = torch.zeros_like(reward)
            trace = torch.zeros(config.workers)
            for t in reversed(range(rollout_size)):
                delta = reward[t] + config.gamma * next_value[t] - value[t]
                trace = delta + config.gamma * config.gae_lambda * continue_episode[t] * trace
                advantages[t] = trace
            targets = (value + advantages).flatten()
            advantages = advantages.flatten()
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
            obs = obs.flatten(0, 1)
            latent = latent.flatten(0, 1)
            old_log_prob = old_log_prob.flatten()
            losses = []
            optimizer.param_groups[0]["lr"] = config.learning_rate * max(0.05, 1 - collected / steps)
            for _ in range(config.epochs):
                order = rng.permutation(len(obs))
                for start in range(0, len(obs), config.batch_size):
                    idx = order[start:start + config.batch_size]
                    distribution = agent.distribution(obs[idx])
                    # The tanh change-of-variables term cancels in the ratio
                    # because both densities evaluate the same latent sample.
                    ratio = (distribution.log_prob(latent[idx]).sum(-1) - old_log_prob[idx]).exp()
                    unclipped = ratio * advantages[idx]
                    clipped = ratio.clamp(1 - config.clip, 1 + config.clip) * advantages[idx]
                    policy_loss = -torch.minimum(unclipped, clipped).mean()
                    value_loss = (agent.value(obs[idx]) - targets[idx]).square().mean()
                    loss = policy_loss + 0.5 * value_loss - 0.002 * distribution.entropy().sum(-1).mean()
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                    optimizer.step()
                    losses.append(float(loss.detach()))
            collected += len(obs)
            row = {
                "steps": collected,
                "episodes": len(completed),
                "recent_training_return": float(np.mean(completed[-20:])) if completed else None,
                "loss": float(np.mean(losses)),
            }
            history.append(row)
            if on_update is not None:
                on_update(agent, len(history), row, collected >= steps)
    finally:
        for environment in environments:
            environment.close()
    return history
