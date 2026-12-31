"""Adapted independent policy-gradient baseline."""

from .policy_network import IPGAgentPolicy
from .trainer import AdaptedIPGConfig, AdaptedIPGTrainer, EpisodeTransition

__all__ = [
    "IPGAgentPolicy",
    "AdaptedIPGConfig",
    "AdaptedIPGTrainer",
    "EpisodeTransition",
]
