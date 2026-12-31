"""Per-agent DQN network for Adapted MADQN.

Spec constraints enforced here:
- local flat observation input only;
- discrete execution-target Q outputs only;
- no GAT, LSTM, attention, GRU, hierarchical encoder, or critic.
"""

from __future__ import annotations

import torch
from torch import nn


class AgentQNetwork(nn.Module):
    """Two-layer MLP mapping one IMR observation to action Q values."""

    def __init__(self, obs_dim: int = 12, action_dim: int = 5, hidden_dim: int = 128) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(self.obs_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.action_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Return Q values with shape ``[..., action_dim]``."""
        return self.net(obs.float())
