"""Adapted MADQN baseline skeleton.

This package is isolated from the H-DAS/Flat-MAPPO and VD-MADQN training
paths. It implements independent per-agent DQN updates for a MADQN-style
recent MARL scheduling baseline adapted to the current MEC/DAG interface.
"""

from .q_network import AgentQNetwork
from .replay_buffer import JointReplayBuffer, JointTransition
from .trainer import AdaptedMADQNConfig, AdaptedMADQNTrainer

__all__ = [
    "AgentQNetwork",
    "JointReplayBuffer",
    "JointTransition",
    "AdaptedMADQNConfig",
    "AdaptedMADQNTrainer",
]
