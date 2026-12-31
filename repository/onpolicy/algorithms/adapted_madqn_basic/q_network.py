"""Single-hidden-layer Q network for Adapted MADQN-basic.

This network is deliberately plain:
- flat per-agent observation input only;
- discrete target-action Q outputs only;
- one hidden layer;
- no GAT, RNN, LSTM/GRU, attention, dueling head, critic, or hierarchy.
"""

from __future__ import annotations

import torch
from torch import nn


class BasicAgentQNetwork(nn.Module):
    """Vanilla MLP mapping one agent observation to discrete-action Q values."""

    def __init__(self, obs_dim: int = 12, action_dim: int = 5, hidden_dim: int = 64) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(self.obs_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.action_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs.float())
