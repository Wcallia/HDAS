"""Plain independent policy-gradient trainer for Adapted IPG."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

try:
    from .policy_network import IPGAgentPolicy
except ImportError:
    from policy_network import IPGAgentPolicy


@dataclass(frozen=True)
class AdaptedIPGConfig:
    num_agents: int = 10
    obs_dim: int = 12
    action_dim: int = 5
    hidden_dim: int = 32
    gamma: float = 0.99
    lr: float = 1e-4
    entropy_coef: float = 0.0
    num_servers: int = 4
    num_clouds: int = 0
    use_dag: bool = True
    use_dag_mask: bool = False
    use_load_mask: bool = False
    use_replay_buffer: bool = False
    use_target_network: bool = False
    use_value_function: bool = False
    use_centralized_critic: bool = False
    use_value_decomposition: bool = False
    parameter_sharing: bool = False
    reward_normalization: bool = False

    def validate_protocol(self) -> None:
        checks = {
            "obs_dim": self.obs_dim == 12,
            "action_dim": self.action_dim == 5,
            "num_servers": self.num_servers == 4,
            "num_clouds": self.num_clouds == 0,
            "use_dag": self.use_dag is True,
            "use_dag_mask": self.use_dag_mask is False,
            "use_load_mask": self.use_load_mask is False,
            "use_replay_buffer": self.use_replay_buffer is False,
            "use_target_network": self.use_target_network is False,
            "use_value_function": self.use_value_function is False,
            "use_centralized_critic": self.use_centralized_critic is False,
            "use_value_decomposition": self.use_value_decomposition is False,
            "parameter_sharing": self.parameter_sharing is False,
            "reward_normalization": self.reward_normalization is False,
        }
        failed = [name for name, ok in checks.items() if not ok]
        if failed:
            raise ValueError(f"IPG protocol violation: {', '.join(failed)}")


@dataclass(frozen=True)
class EpisodeTransition:
    obs: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    available_actions: np.ndarray


class AdaptedIPGTrainer:
    """Independent REINFORCE-style policies without replay or critics."""

    def __init__(self, config: AdaptedIPGConfig, device: torch.device | str = "cpu") -> None:
        config.validate_protocol()
        self.config = config
        self.device = torch.device(device)
        self.policies = nn.ModuleList([
            IPGAgentPolicy(config.obs_dim, config.action_dim, config.hidden_dim)
            for _ in range(config.num_agents)
        ]).to(self.device)
        self.optimizer = torch.optim.Adam(self.policies.parameters(), lr=config.lr)
        self.train_steps = 0

    @torch.no_grad()
    def act(self, obs: np.ndarray, available_actions: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
        _ = rng
        obs_arr = np.asarray(obs, dtype=np.float32)
        mask_arr = np.asarray(available_actions, dtype=np.float32)
        self._validate_joint_arrays(obs_arr, mask_arr)
        actions: List[int] = []
        for agent_id, policy in enumerate(self.policies):
            obs_tensor = torch.as_tensor(obs_arr[agent_id], dtype=torch.float32, device=self.device).unsqueeze(0)
            logits = policy(obs_tensor)[0]
            invalid = torch.as_tensor(mask_arr[agent_id] <= 0.0, dtype=torch.bool, device=self.device)
            masked_logits = logits.masked_fill(invalid, -1.0e9)
            dist = Categorical(logits=masked_logits)
            action = int(dist.sample().item())
            if mask_arr[agent_id, action] <= 0.0:
                raise ValueError(f"policy sampled masked action: agent={agent_id}, action={action}")
            actions.append(action)
        return np.asarray(actions, dtype=np.int64)

    def train_on_episode(self, transitions: List[EpisodeTransition]) -> Dict[str, float]:
        if not transitions:
            raise ValueError("cannot train IPG on an empty episode")
        self._validate_episode(transitions)
        rewards = np.stack([t.rewards for t in transitions]).astype(np.float32)
        team_rewards = rewards.sum(axis=1)
        returns = self._discounted_returns(team_rewards)
        returns_tensor = torch.as_tensor(returns, dtype=torch.float32, device=self.device)

        loss_terms = []
        entropy_terms = []
        log_prob_values = []
        for step_id, transition in enumerate(transitions):
            obs_arr = np.asarray(transition.obs, dtype=np.float32)
            mask_arr = np.asarray(transition.available_actions, dtype=np.float32)
            action_arr = np.asarray(transition.actions, dtype=np.int64)
            for agent_id, policy in enumerate(self.policies):
                obs_tensor = torch.as_tensor(obs_arr[agent_id], dtype=torch.float32, device=self.device).unsqueeze(0)
                logits = policy(obs_tensor)[0]
                invalid = torch.as_tensor(mask_arr[agent_id] <= 0.0, dtype=torch.bool, device=self.device)
                masked_logits = logits.masked_fill(invalid, -1.0e9)
                dist = Categorical(logits=masked_logits)
                action_tensor = torch.as_tensor(action_arr[agent_id], dtype=torch.long, device=self.device)
                log_prob = dist.log_prob(action_tensor)
                loss_terms.append(-log_prob * returns_tensor[step_id])
                entropy_terms.append(dist.entropy())
                log_prob_values.append(float(log_prob.detach().cpu().item()))

        policy_loss = torch.stack(loss_terms).mean()
        entropy = torch.stack(entropy_terms).mean()
        loss = policy_loss - self.config.entropy_coef * entropy
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        self.train_steps += 1
        return {
            "adapted_ipg/loss": float(loss.detach().cpu().item()),
            "adapted_ipg/policy_loss": float(policy_loss.detach().cpu().item()),
            "adapted_ipg/entropy": float(entropy.detach().cpu().item()),
            "adapted_ipg/return_mean": float(np.mean(returns)),
            "adapted_ipg/return_final": float(returns[-1]),
            "adapted_ipg/log_prob_mean": float(np.mean(log_prob_values)),
        }

    def _discounted_returns(self, rewards: np.ndarray) -> np.ndarray:
        out = np.zeros_like(rewards, dtype=np.float32)
        running = 0.0
        for idx in range(len(rewards) - 1, -1, -1):
            running = float(rewards[idx]) + self.config.gamma * running
            out[idx] = running
        return out

    def _validate_joint_arrays(self, obs: np.ndarray, available_actions: np.ndarray) -> None:
        if obs.shape != (self.config.num_agents, self.config.obs_dim):
            raise ValueError(f"obs shape {obs.shape} != {(self.config.num_agents, self.config.obs_dim)}")
        if available_actions.shape != (self.config.num_agents, self.config.action_dim):
            raise ValueError(f"available_actions shape {available_actions.shape} != {(self.config.num_agents, self.config.action_dim)}")
        if not np.all(np.isfinite(obs)) or not np.all(np.isfinite(available_actions)):
            raise ValueError("obs or available_actions contains NaN/Inf")
        if np.any((available_actions > 0.0).sum(axis=1) <= 0):
            raise ValueError("at least one agent has no physically available action")

    def _validate_episode(self, transitions: List[EpisodeTransition]) -> None:
        for transition in transitions:
            obs = np.asarray(transition.obs)
            actions = np.asarray(transition.actions)
            rewards = np.asarray(transition.rewards)
            mask = np.asarray(transition.available_actions)
            self._validate_joint_arrays(obs.astype(np.float32), mask.astype(np.float32))
            if actions.shape != (self.config.num_agents,):
                raise ValueError(f"actions shape {actions.shape} != {(self.config.num_agents,)}")
            if rewards.shape != (self.config.num_agents,):
                raise ValueError(f"rewards shape {rewards.shape} != {(self.config.num_agents,)}")
            if not np.issubdtype(actions.dtype, np.integer):
                raise ValueError("actions must be integer ids")
            if np.any(actions < 0) or np.any(actions >= self.config.action_dim):
                raise ValueError("actions contain out-of-range ids")
            if not np.all(np.isfinite(rewards)):
                raise ValueError("rewards contain NaN/Inf")
            for agent_id, action in enumerate(actions.astype(np.int64)):
                if mask[agent_id, action] <= 0.0:
                    raise ValueError(f"episode contains masked action: agent={agent_id}, action={int(action)}")
