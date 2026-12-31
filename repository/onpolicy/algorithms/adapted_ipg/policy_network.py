"""Plain per-agent policy network for Adapted IPG.

The network maps one flat agent observation to logits over discrete target
actions. It intentionally has no GNN, recurrent state, attention, critic,
value-decomposition head, replay logic, or hierarchy.
"""

from __future__ import annotations

import torch
from torch import nn


class IPGAgentPolicy(nn.Module):
    """Small MLP policy for one independent agent."""

    def __init__(self, obs_dim: int = 12, action_dim: int = 5, hidden_dim: int = 32) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(self.obs_dim, self.hidden_dim),
            nn.Tanh(),
            nn.Linear(self.hidden_dim, self.action_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs.float())
