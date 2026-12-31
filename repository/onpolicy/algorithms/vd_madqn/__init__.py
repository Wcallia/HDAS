"""Adapted VD-MADQN baseline skeleton.

This package is intentionally isolated from the existing H-DAS/Flat-MAPPO
training path. It implements the algorithm-side building blocks required by the
adaptation specification without changing the MEC environment dynamics.
"""

from .q_network import AgentQNetwork
from .replay_buffer import JointReplayBuffer, JointTransition
from .trainer import AdaptedVDMADQNConfig, AdaptedVDMADQNTrainer

__all__ = [
    "AgentQNetwork",
    "JointReplayBuffer",
    "JointTransition",
    "AdaptedVDMADQNConfig",
    "AdaptedVDMADQNTrainer",
]