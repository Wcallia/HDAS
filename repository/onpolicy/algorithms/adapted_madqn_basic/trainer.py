"""Vanilla independent DQN trainer for Adapted MADQN-basic."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch
from torch import nn

try:
    from .q_network import BasicAgentQNetwork
except ImportError:
    from q_network import BasicAgentQNetwork


@dataclass(frozen=True)
class AdaptedMADQNBasicConfig:
    num_agents: int = 10
    obs_dim: int = 12
    action_dim: int = 5
    hidden_dim: int = 64
    gamma: float = 0.99
    lr: float = 5e-4
    target_update_interval: int = 400
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 8000
    num_servers: int = 4
    num_clouds: int = 0
    use_dag: bool = True
    use_dag_mask: bool = False
    use_load_mask: bool = False
    parameter_sharing: bool = False
    double_dqn: bool = False
    dueling_head: bool = False
    prioritized_replay: bool = False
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
            "parameter_sharing": self.parameter_sharing is False,
            "double_dqn": self.double_dqn is False,
            "dueling_head": self.dueling_head is False,
            "prioritized_replay": self.prioritized_replay is False,
            "reward_normalization": self.reward_normalization is False,
        }
        failed = [name for name, ok in checks.items() if not ok]
        if failed:
            raise ValueError(f"Adapted MADQN-basic protocol violation: {', '.join(failed)}")


class AdaptedMADQNBasicTrainer:
    """Independent vanilla DQN agents with no coordination or decomposition."""

    def __init__(self, config: AdaptedMADQNBasicConfig, device: torch.device | str = "cpu") -> None:
        config.validate_protocol()
        self.config = config
        self.device = torch.device(device)
        self.q_networks = nn.ModuleList([
            BasicAgentQNetwork(config.obs_dim, config.action_dim, config.hidden_dim)
            for _ in range(config.num_agents)
        ]).to(self.device)
        self.target_networks = nn.ModuleList([
            BasicAgentQNetwork(config.obs_dim, config.action_dim, config.hidden_dim)
            for _ in range(config.num_agents)
        ]).to(self.device)
        self.optimizer = torch.optim.Adam(self.q_networks.parameters(), lr=config.lr)
        self.train_steps = 0
        self.hard_update_targets()

    def hard_update_targets(self) -> None:
        for target, online in zip(self.target_networks, self.q_networks):
            target.load_state_dict(online.state_dict())

    def epsilon(self, env_step: int) -> float:
        frac = min(max(env_step, 0) / max(self.config.epsilon_decay_steps, 1), 1.0)
        return self.config.epsilon_start + frac * (self.config.epsilon_end - self.config.epsilon_start)

    @torch.no_grad()
    def act(self, obs: np.ndarray, available_actions: np.ndarray, env_step: int, rng: np.random.Generator | None = None) -> np.ndarray:
        rng = rng or np.random.default_rng()
        obs_arr = np.asarray(obs, dtype=np.float32)
        mask_arr = np.asarray(available_actions, dtype=np.float32)
        self._validate_joint_arrays(obs_arr, mask_arr)
        eps = self.epsilon(env_step)
        actions: List[int] = []
        for agent_id, q_net in enumerate(self.q_networks):
            valid = np.flatnonzero(mask_arr[agent_id] > 0.0)
            if valid.size == 0:
                raise ValueError(f"agent {agent_id} has no physically available action")
            if rng.random() < eps:
                actions.append(int(rng.choice(valid)))
                continue
            q_values = q_net(torch.as_tensor(obs_arr[agent_id], dtype=torch.float32, device=self.device).unsqueeze(0))[0]
            invalid = torch.as_tensor(mask_arr[agent_id] <= 0.0, dtype=torch.bool, device=self.device)
            q_values = q_values.masked_fill(invalid, -torch.inf)
            actions.append(int(torch.argmax(q_values).item()))
        return np.asarray(actions, dtype=np.int64)

    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        obs = batch["obs"].to(self.device)
        actions = batch["actions"].to(self.device)
        rewards = batch["rewards"].to(self.device)
        next_obs = batch["next_obs"].to(self.device)
        dones = batch["dones"].to(self.device)
        truncated = batch["truncated"].to(self.device)
        available_actions = batch["available_actions"].to(self.device)
        next_available_actions = batch["next_available_actions"].to(self.device)
        episode_done = self._episode_done_from_agent_dones(dones)
        episode_truncated = self._validate_truncated(truncated, episode_done)
        self._validate_batch_actions(actions, available_actions)
        self._validate_next_available_actions(next_available_actions, episode_done)

        chosen_qs = []
        target_qs = []
        losses = []
        for agent_id in range(self.config.num_agents):
            q_all = self.q_networks[agent_id](obs[:, agent_id, :])
            chosen_q = q_all.gather(1, actions[:, agent_id].long().unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                next_q_all = self.target_networks[agent_id](next_obs[:, agent_id, :])
                invalid = next_available_actions[:, agent_id, :] <= 0.0
                next_q_all = next_q_all.masked_fill(invalid, -torch.inf)
                max_next_q = torch.max(next_q_all, dim=1).values
                max_next_q = torch.where(torch.isfinite(max_next_q), max_next_q, torch.zeros_like(max_next_q))
                td_target = rewards[:, agent_id] + self.config.gamma * (1.0 - episode_done) * max_next_q
            chosen_qs.append(chosen_q)
            target_qs.append(td_target)
            losses.append((td_target - chosen_q) ** 2)

        q_chosen = torch.stack(chosen_qs, dim=1)
        target_q = torch.stack(target_qs, dim=1)
        loss = torch.stack(losses, dim=1).mean()
        return {
            "loss": loss,
            "q_chosen": q_chosen.detach(),
            "target_q": target_q.detach(),
            "reward_mean": rewards.mean(dim=1).detach(),
            "episode_done": episode_done.detach(),
            "truncated": episode_truncated.detach(),
        }

    def train_on_batch(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        out = self.compute_loss(batch)
        self.optimizer.zero_grad(set_to_none=True)
        out["loss"].backward()
        self.optimizer.step()
        self.train_steps += 1
        target_sync_performed = False
        if self.train_steps % self.config.target_update_interval == 0:
            self.hard_update_targets()
            target_sync_performed = True
        return {
            "adapted_madqn_basic/loss": float(out["loss"].detach().cpu().item()),
            "adapted_madqn_basic/q_mean": float(out["q_chosen"].mean().cpu().item()),
            "adapted_madqn_basic/target_q_mean": float(out["target_q"].mean().cpu().item()),
            "adapted_madqn_basic/reward_mean": float(out["reward_mean"].mean().cpu().item()),
            "adapted_madqn_basic/target_sync_performed": float(target_sync_performed),
        }

    def _validate_joint_arrays(self, obs: np.ndarray, available_actions: np.ndarray) -> None:
        if obs.shape != (self.config.num_agents, self.config.obs_dim):
            raise ValueError(f"obs shape {obs.shape} != {(self.config.num_agents, self.config.obs_dim)}")
        if available_actions.shape != (self.config.num_agents, self.config.action_dim):
            raise ValueError(f"available_actions shape {available_actions.shape} != {(self.config.num_agents, self.config.action_dim)}")
        if not np.all(np.isfinite(obs)) or not np.all(np.isfinite(available_actions)):
            raise ValueError("obs or available_actions contains NaN/Inf")

    def _episode_done_from_agent_dones(self, dones: torch.Tensor) -> torch.Tensor:
        if dones.ndim != 2 or dones.shape[1] != self.config.num_agents:
            raise ValueError(f"dones shape {tuple(dones.shape)} is not [batch, {self.config.num_agents}]")
        if not torch.all((dones == 0.0) | (dones == 1.0)):
            raise ValueError("dones must be binary 0/1 values")
        done_sum = dones.sum(dim=1)
        mixed = (done_sum > 0.0) & (done_sum < float(self.config.num_agents))
        if torch.any(mixed):
            raise ValueError("mixed per-agent done is not allowed")
        return (done_sum > 0.0).float()

    def _validate_truncated(self, truncated: torch.Tensor, episode_done: torch.Tensor) -> torch.Tensor:
        if truncated.ndim != 2 or truncated.shape[1] != self.config.num_agents:
            raise ValueError(f"truncated shape {tuple(truncated.shape)} is not [batch, {self.config.num_agents}]")
        if not torch.all((truncated == 0.0) | (truncated == 1.0)):
            raise ValueError("truncated must be binary 0/1 values")
        truncated_sum = truncated.sum(dim=1)
        mixed = (truncated_sum > 0.0) & (truncated_sum < float(self.config.num_agents))
        if torch.any(mixed):
            raise ValueError("mixed per-agent truncated is not allowed")
        episode_truncated = (truncated_sum > 0.0).float()
        if torch.any((episode_done > 0.0) & (episode_truncated > 0.0)):
            raise ValueError("done=1 transition cannot also be truncated=1")
        return episode_truncated

    def _validate_batch_actions(self, actions: torch.Tensor, available_actions: torch.Tensor) -> None:
        if torch.any(actions < 0) or torch.any(actions >= self.config.action_dim):
            raise ValueError("actions contain out-of-range action ids")
        chosen_available = available_actions.gather(2, actions.long().unsqueeze(-1)).squeeze(-1)
        if torch.any(chosen_available <= 0.0):
            raise ValueError("batch contains an action forbidden by available_actions")

    def _validate_next_available_actions(self, next_available_actions: torch.Tensor, episode_done: torch.Tensor) -> None:
        valid_counts = (next_available_actions > 0.0).sum(dim=2)
        nonterminal = episode_done <= 0.0
        if torch.any(valid_counts[nonterminal] <= 0):
            raise ValueError("non-terminal transition has no valid next action for at least one agent")
