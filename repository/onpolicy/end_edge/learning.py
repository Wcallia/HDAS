"""Version-pure event rollouts and clipped PPO over legal joint actions."""

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .environment import Feedback, Snapshot
from .policy import GraphInputs, knowledge_kl


@dataclass(frozen=True)
class Learning:
    lr: float
    epochs: int
    batch_size: int
    knowledge_weight: float
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    value_weight: float = 0.5
    max_grad_norm: float = 0.5

    def __post_init__(self):
        rates = (self.lr, self.clip, self.value_weight, self.max_grad_norm)
        if any(not math.isfinite(x) or x <= 0 for x in rates):
            raise ValueError("PPO rates and norm caps must be finite and positive")
        if not 0 < self.gamma <= 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError("Invalid GAE discount")
        if self.epochs < 1 or self.batch_size < 1 or not math.isfinite(self.knowledge_weight):
            raise ValueError("Invalid optimizer budget")
        if self.knowledge_weight < 0:
            raise ValueError("Knowledge weight must be nonnegative")


@dataclass
class Sample:
    snapshot: Snapshot
    hidden: torch.Tensor
    encoded: torch.Tensor
    action: int
    log_probability: float
    value: float
    behavior_version: int
    feedback: Feedback
    reward: float


@dataclass
class Rollout:
    samples: list[Sample]
    graphs: GraphInputs
    bootstrap_value: float


def generalized_advantage(rollout: Rollout, config: Learning):
    values = [sample.value for sample in rollout.samples] + [rollout.bootstrap_value]
    advantages = np.zeros(len(rollout.samples), dtype=np.float32)
    trace = 0.0
    for step in reversed(range(len(advantages))):
        delta = rollout.samples[step].reward + config.gamma * values[step + 1] - values[step]
        trace = delta + config.gamma * config.gae_lambda * trace
        advantages[step] = trace
    return advantages, advantages + np.asarray(values[:-1], dtype=np.float32)


def _encode_batch(policy, samples, graphs):
    states = torch.from_numpy(np.stack([sample.snapshot.state for sample in samples]))
    hidden = torch.stack([sample.hidden for sample in samples])
    temporal, _ = policy.temporal_embeddings(states, hidden)
    graph_cache = {}
    result = []
    for sample, step, graph in zip(samples, temporal, graphs):
        identity = id(graph)
        if identity not in graph_cache:
            graph_cache[identity] = policy.graph_embeddings(graph)
        result.append(policy.pair_embeddings(sample.snapshot, step, graph_cache[identity]))
    return result


def optimize(policy, rollouts, config, rng, *, online, optimizer=None):
    samples = [sample for rollout in rollouts for sample in rollout.samples]
    if not samples or len({sample.behavior_version for sample in samples}) != 1:
        raise ValueError("PPO requires nonempty samples from one behavior version")
    graphs = [rollout.graphs for rollout in rollouts for _ in rollout.samples]
    targets = [generalized_advantage(rollout, config) for rollout in rollouts]
    advantage = torch.from_numpy(np.concatenate([part[0] for part in targets]))
    returns = torch.from_numpy(np.concatenate([part[1] for part in targets]))
    advantage = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-6)
    action = torch.tensor([sample.action for sample in samples])
    behavior = torch.tensor([sample.log_probability for sample in samples], dtype=torch.float64)
    trainable = [parameter for parameter in policy.parameters() if parameter.requires_grad]
    if optimizer is None:
        optimizer = torch.optim.Adam(trainable, lr=config.lr)
    losses, penalties = [], []
    for _ in range(config.epochs):
        order = rng.permutation(len(samples))
        for start in range(0, len(order), config.batch_size):
            indices = order[start:start + config.batch_size]
            batch = [samples[i] for i in indices]
            if online:
                features = [sample.encoded for sample in batch]
            else:
                features = _encode_batch(policy, batch, [graphs[i] for i in indices])
            encoded = pad_sequence(features, batch_first=True)
            eft = pad_sequence([torch.from_numpy(sample.snapshot.eft_seconds) for sample in batch],
                               batch_first=True)
            lengths = torch.tensor([len(feature) for feature in features])
            mask = torch.arange(eft.shape[1])[None, :] < lengths[:, None]
            logits, values = policy.score(encoded, eft, mask)
            log_probs = F.log_softmax(logits, dim=-1)
            selected = log_probs.gather(1, action[indices, None]).squeeze(1)
            ratio = torch.exp(selected - behavior[indices])
            surrogate = torch.minimum(ratio * advantage[indices],
                                      ratio.clamp(1.0 - config.clip, 1.0 + config.clip) * advantage[indices])
            penalty = knowledge_kl(policy, logits, eft, mask) if policy.use_prior else logits.new_zeros(())
            loss = -surrogate.mean() + config.knowledge_weight * penalty
            loss = loss + config.value_weight * F.mse_loss(values, returns[indices])
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite PPO objective")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, config.max_grad_norm, error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
            penalties.append(float(penalty.detach()))
    return {"samples": len(samples), "epochs": config.epochs, "optimizer_steps": len(losses),
            "loss_mean": float(np.mean(losses)), "knowledge_kl_mean": float(np.mean(penalties))}
