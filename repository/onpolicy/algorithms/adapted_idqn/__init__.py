"""Plain IDQN package.

This baseline is intentionally limited to independent vanilla DQN agents. It is
kept separate from the previously frozen MADQN evidence.
"""

from .q_network import IDQNAgentQNetwork
from .replay_buffer import JointReplayBuffer, JointTransition
from .trainer import AdaptedIDQNConfig, AdaptedIDQNTrainer

__all__ = [
    "IDQNAgentQNetwork",
    "JointReplayBuffer",
    "JointTransition",
    "AdaptedIDQNConfig",
    "AdaptedIDQNTrainer",
]



