"""Joint replay buffer for Adapted MADQN.

The buffer stores one joint multi-agent transition per environment time step.
It must not store H-DAS hidden states, evaluation metrics, or derived DAG/GAT
features. Shapes follow the same environment interface as VD-MADQN, but the
trainer uses independent per-agent DQN targets instead of value decomposition.

obs:                    [N, obs_dim]
actions:                [N]
rewards:                [N]
next_obs:               [N, obs_dim]
dones:                  [N]
truncated:              [N]
available_actions:      [N, action_dim]
next_available_actions: [N, action_dim]
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch


@dataclass(frozen=True)
class JointTransition:
    obs: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_obs: np.ndarray
    dones: np.ndarray
    truncated: np.ndarray
    available_actions: np.ndarray
    next_available_actions: np.ndarray


class JointReplayBuffer:
    """Circular joint replay buffer for independent MADQN updates."""

    def __init__(self, capacity: int, num_agents: int, obs_dim: int, action_dim: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = int(capacity)
        self.num_agents = int(num_agents)
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self._storage: List[JointTransition] = []
        self._pos = 0

    def __len__(self) -> int:
        return len(self._storage)

    def push(self, transition: JointTransition) -> None:
        self._validate_transition(transition)
        if len(self._storage) < self.capacity:
            self._storage.append(transition)
        else:
            self._storage[self._pos] = transition
        self._pos = (self._pos + 1) % self.capacity

    def sample(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
        rng: np.random.Generator | None = None,
    ) -> Dict[str, torch.Tensor]:
        if len(self._storage) < batch_size:
            raise ValueError(f"not enough samples: have {len(self._storage)}, need {batch_size}")
        rng = rng or np.random.default_rng()
        idx = rng.choice(len(self._storage), size=batch_size, replace=False)
        batch = [self._storage[int(i)] for i in idx]
        arrays = {
            "obs": np.stack([t.obs for t in batch]),
            "actions": np.stack([t.actions for t in batch]),
            "rewards": np.stack([t.rewards for t in batch]),
            "next_obs": np.stack([t.next_obs for t in batch]),
            "dones": np.stack([t.dones for t in batch]),
            "truncated": np.stack([t.truncated for t in batch]),
            "available_actions": np.stack([t.available_actions for t in batch]),
            "next_available_actions": np.stack([t.next_available_actions for t in batch]),
        }
        return {
            "obs": torch.as_tensor(arrays["obs"], dtype=torch.float32, device=device),
            "actions": torch.as_tensor(arrays["actions"], dtype=torch.long, device=device),
            "rewards": torch.as_tensor(arrays["rewards"], dtype=torch.float32, device=device),
            "next_obs": torch.as_tensor(arrays["next_obs"], dtype=torch.float32, device=device),
            "dones": torch.as_tensor(arrays["dones"], dtype=torch.float32, device=device),
            "truncated": torch.as_tensor(arrays["truncated"], dtype=torch.float32, device=device),
            "available_actions": torch.as_tensor(arrays["available_actions"], dtype=torch.float32, device=device),
            "next_available_actions": torch.as_tensor(arrays["next_available_actions"], dtype=torch.float32, device=device),
        }

    def _validate_transition(self, t: JointTransition) -> None:
        expected = {
            "obs": (self.num_agents, self.obs_dim),
            "actions": (self.num_agents,),
            "rewards": (self.num_agents,),
            "next_obs": (self.num_agents, self.obs_dim),
            "dones": (self.num_agents,),
            "truncated": (self.num_agents,),
            "available_actions": (self.num_agents, self.action_dim),
            "next_available_actions": (self.num_agents, self.action_dim),
        }
        arrays = {}
        for name, shape in expected.items():
            arr = np.asarray(getattr(t, name))
            if arr.shape != shape:
                raise ValueError(f"{name} shape {arr.shape} != {shape}")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{name} contains NaN or Inf")
            arrays[name] = arr

        actions = arrays["actions"]
        if not np.issubdtype(actions.dtype, np.integer):
            raise ValueError("actions must be integer discrete action ids")
        if np.any(actions < 0) or np.any(actions >= self.action_dim):
            raise ValueError("actions contain out-of-range action ids")

        available = arrays["available_actions"]
        for agent_id, action in enumerate(actions.astype(np.int64)):
            if available[agent_id, action] <= 0.0:
                raise ValueError(f"masked action stored: agent={agent_id}, action={int(action)}")

        dones = arrays["dones"].astype(np.float32)
        if not np.all((dones == 0.0) | (dones == 1.0)):
            raise ValueError("dones must be binary 0/1 values")
        done_sum = float(dones.sum())
        if done_sum not in (0.0, float(self.num_agents)):
            raise ValueError("mixed per-agent done is not allowed; use a unified episode_done")

        truncated = arrays["truncated"].astype(np.float32)
        if not np.all((truncated == 0.0) | (truncated == 1.0)):
            raise ValueError("truncated must be binary 0/1 values")
        truncated_sum = float(truncated.sum())
        if truncated_sum not in (0.0, float(self.num_agents)):
            raise ValueError("mixed per-agent truncated is not allowed; use a unified truncated flag")
        if done_sum == float(self.num_agents) and truncated_sum > 0.0:
            raise ValueError("done=1 transition cannot also be truncated=1")
