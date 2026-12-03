"""Device-resident visual PPO interface, storage and timeout-correct returns.

This trains a small visual policy, not GR00T. Homie's existing CPU inference
remains unchanged; observations and PPO rollout/minibatch tensors stay on GPU.
"""

import torch
from torch import nn
from torch.distributions import Normal


class TensorWheelEnv:
    def __init__(self, env, *, emulate_numpy_bridge=False):
        self.env = env
        self.device = env.device
        self.num_envs = env.num_envs
        self.emulate_numpy_bridge = emulate_numpy_bridge
        self.bridge_roundtrips = 0
        bounds = env.action_manager.get_term("wbc").action_bounds[0]
        self.center = bounds.mean(-1)
        self.scale = (bounds[:, 1] - bounds[:, 0]) / 2

    def _bridge(self, value):
        if not self.emulate_numpy_bridge:
            return value
        # Controlled A/B: same network and trainer, only the transfer boundary changes.
        self.bridge_roundtrips += 1
        return torch.as_tensor(value.detach().cpu().numpy().copy(), device=self.device)

    def _obs(self, obs):
        return {k: self._bridge(v) for k, v in obs["policy"].items()}

    def reset(self, *, seed=42):
        obs, _ = self.env.reset(seed=seed)
        return self._obs(obs)

    def step(self, normalized):
        action = self.center + self.scale * self._bridge(normalized.detach()).clamp(-1, 1)
        obs, reward, terminated, truncated, info = self.env.step(action)
        # Own the mapping: Isaac Lab reuses its extras dict on the next step.
        extra = dict(info)
        if "final_observation" in extra:
            extra["final_observation"] = self._obs(extra["final_observation"])
        return (
            self._obs(obs),
            self._bridge(reward),
            self._bridge(terminated),
            self._bridge(truncated),
            extra,
        )


class VisualActorCritic(nn.Module):
    def __init__(self, observation, initial_action):
        super().__init__()
        self.camera_keys = tuple(k for k in observation if k != "proprio")
        self.vision = nn.ModuleDict(
            {
                k: nn.Sequential(
                    nn.Conv2d(3, 16, 5, stride=4),
                    nn.ReLU(),
                    nn.Conv2d(16, 32, 3, stride=2),
                    nn.ReLU(),
                    nn.Conv2d(32, 32, 3, stride=2),
                    nn.ReLU(),
                    nn.AdaptiveAvgPool2d((3, 3)),
                    nn.Flatten(),
                    nn.Linear(288, 128),
                    nn.ReLU(),
                )
                for k in self.camera_keys
            }
        )
        self.proprio = nn.Sequential(nn.Linear(observation["proprio"].shape[-1], 128), nn.Tanh())
        self.trunk = nn.Sequential(nn.Linear(128 * (len(self.camera_keys) + 1), 128), nn.Tanh())
        self.actor = nn.Linear(128, initial_action.numel())
        self.critic = nn.Linear(128, 1)
        nn.init.zeros_(self.actor.weight)
        nn.init.zeros_(self.actor.bias)
        self.register_buffer("initial_bias", torch.atanh(initial_action.clamp(-0.999, 0.999)))
        self.log_std = nn.Parameter(torch.full_like(initial_action, -3.0))

    def forward(self, obs):
        features = [
            self.vision[k](obs[k].permute(0, 3, 1, 2).float() / 255.0) for k in self.camera_keys
        ]
        features.append(self.proprio(obs["proprio"]))
        features = self.trunk(torch.cat(features, -1))
        mean = torch.tanh(self.actor(features) + self.initial_bias)
        # PPO stores the original Gaussian sample/log probability; only the
        # executed command is clipped, matching the standard clipped-action scheme.
        return (
            Normal(mean, self.log_std.clamp(-6, 1).exp(), validate_args=False),
            self.critic(features).squeeze(-1),
        )


def timeout_rewards(rewards, terminated, truncated, terminal_ids, terminal_values, gamma):
    """Bootstrap only timeouts from their PRE-reset sensor observation."""
    corrected = rewards.clone()
    mask = truncated[terminal_ids] & ~terminated[terminal_ids]
    corrected[terminal_ids] += gamma * terminal_values * mask
    return corrected


def generalized_advantages(rewards, values, dones, last_value, gamma=0.99, lam=0.95):
    advantages = torch.empty_like(rewards)
    carry = torch.zeros_like(last_value)
    next_value = last_value
    for t in reversed(range(len(rewards))):
        live = (~dones[t]).to(rewards.dtype)
        delta = rewards[t] + gamma * next_value * live - values[t]
        carry = delta + gamma * lam * live * carry
        advantages[t] = carry
        next_value = values[t]
    return advantages, advantages + values


class TensorPPO:
    def __init__(self, env, observation, *, horizon=64, batch_size=32, epochs=2):
        self.env = env
        self.horizon, self.batch_size, self.epochs = horizon, batch_size, epochs
        initial = env.env.action_manager.get_term("wbc").initial_action[0]
        self.policy = VisualActorCritic(observation, (initial - env.center) / env.scale).to(
            env.device
        )
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=3e-4)
        shape = (horizon, env.num_envs)
        self.observations = {
            k: torch.empty((*shape, *v.shape[1:]), dtype=v.dtype, device=v.device)
            for k, v in observation.items()
        }
        self.actions = torch.empty((*shape, 65), device=env.device)
        self.log_probs = torch.empty(shape, device=env.device)
        self.values = torch.empty_like(self.log_probs)
        self.rewards = torch.empty_like(self.log_probs)
        self.dones = torch.empty(shape, dtype=torch.bool, device=env.device)
        self.terminations = torch.zeros((), dtype=torch.long, device=env.device)
        self.timeouts = torch.zeros_like(self.terminations)

    @torch.no_grad()
    def collect(self, obs):
        for t in range(self.horizon):
            for k in self.observations:
                self.observations[k][t].copy_(obs[k])
            dist, value = self.policy(obs)
            action = dist.sample()
            self.actions[t].copy_(action)
            self.log_probs[t].copy_(dist.log_prob(action).sum(-1))
            self.values[t].copy_(value)
            obs, reward, term, trunc, extra = self.env.step(action)
            terminal = extra.get("final_observation")
            if terminal is not None:
                _, terminal_value = self.policy(terminal)
                ids = extra.get("final_observation_env_ids")
                if ids is None:
                    ids = torch.arange(self.env.num_envs, device=self.env.device)
                reward = timeout_rewards(reward, term, trunc, ids, terminal_value, 0.99)
            self.rewards[t].copy_(reward)
            self.dones[t].copy_(term | trunc)
            self.terminations += term.sum()
            self.timeouts += trunc.sum()
        _, last_value = self.policy(obs)
        advantages, returns = generalized_advantages(
            self.rewards, self.values, self.dones, last_value
        )
        return obs, advantages, returns

    def update(self, advantages, returns):
        total = self.horizon * self.env.num_envs
        flat_obs = {k: v.flatten(0, 1) for k, v in self.observations.items()}
        actions = self.actions.flatten(0, 1)
        old_log_probs = self.log_probs.flatten()
        advantages, returns = advantages.flatten(), returns.flatten()
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        losses = torch.zeros(3, device=self.env.device)
        count = 0
        for _ in range(self.epochs):
            order = torch.randperm(total, device=self.env.device)
            for ids in order.split(self.batch_size):
                dist, value = self.policy({k: v[ids] for k, v in flat_obs.items()})
                log_prob = dist.log_prob(actions[ids]).sum(-1)
                ratio = (log_prob - old_log_probs[ids]).exp()
                surrogate = torch.minimum(
                    ratio * advantages[ids], ratio.clamp(0.8, 1.2) * advantages[ids]
                )
                value_loss = (returns[ids] - value).square().mean()
                entropy = dist.entropy().sum(-1).mean()
                loss = -surrogate.mean() + 0.5 * value_loss
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                self.optimizer.step()
                losses += torch.stack((loss.detach(), value_loss.detach(), entropy.detach()))
                count += 1
        return losses / count
