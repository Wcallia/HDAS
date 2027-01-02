"""Shared action distribution for rollout, PPO, and version screening."""

from dataclasses import dataclass
import hashlib

import numpy as np
import torch
from torch import nn

from onpolicy.algorithms.utils.dag_encoder import DAGEncoder
from onpolicy.algorithms.utils.rnn import RNNLayer
from onpolicy.utils.eft_kl import mean_kl_from_logits

from .environment import PAIR_DIM, STATE_DIM, Snapshot
from .scenario import Trace


EMBED_DIM = 12
RECURRENT_DIM = 16
ENCODED_DIM = PAIR_DIM + RECURRENT_DIM + 2 * EMBED_DIM
ILLEGAL_LOGIT = -1e10
ONLINE_PREFIXES = ("residual_head.", "value_network.")


@dataclass
class GraphInputs:
    nodes: torch.Tensor
    adjacency: torch.Tensor
    edges: torch.Tensor

    @classmethod
    def from_trace(cls, trace: Trace):
        r, n = len(trace.requests), trace.scenario.tasks
        nodes = torch.zeros((r, n, 7))
        adjacency = torch.zeros((r, n, n), dtype=torch.bool)
        edges = torch.zeros((r, n, n, 1))
        for request in trace.requests:
            graph = request.graph
            index = {task: row for row, task in enumerate(request.order)}
            depth = {}
            for task in request.order:
                attrs = graph.nodes[task]
                depth[task] = 1 + max((depth[parent] for parent in graph.predecessors(task)), default=0)
                nodes[request.index, index[task]] = torch.tensor([
                    attrs["compute_workload"] / 5e9, attrs["input_size"] / 1500.0,
                    attrs["output_size"] / 500.0, graph.in_degree(task) / n,
                    graph.out_degree(task) / n, depth[task] / n, float(attrs["edge_only"]),
                ])
            for source, target in graph.edges():
                i, j = index[source], index[target]
                adjacency[request.index, i, j] = adjacency[request.index, j, i] = True
                edges[request.index, i, j, 0] = edges[request.index, j, i, 0] = (
                    graph.nodes[source]["output_size"] / 500.0
                )
        return cls(nodes, adjacency, edges)


class Policy(nn.Module):
    def __init__(self, *, use_prior=True, use_dag=True, eft_scale=1.0):
        super().__init__()
        if not np.isfinite(eft_scale) or eft_scale <= 0:
            raise ValueError("EFT scale must be finite and positive")
        self.use_prior = use_prior
        self.use_dag = use_dag
        self.eft_scale = eft_scale
        self.graph_encoder = DAGEncoder(
            node_feat_dim=7, hidden_dim=EMBED_DIM, output_dim=EMBED_DIM,
            num_heads=2, num_layers=2, dropout=0.0, use_edge_features=True,
        )
        self.temporal_encoder = RNNLayer(STATE_DIM, RECURRENT_DIM, 1, use_orthogonal=True)
        self.residual_head = nn.Sequential(
            nn.Linear(ENCODED_DIM, 32), nn.Tanh(), nn.Linear(32, 1),
        )
        self.value_network = nn.Sequential(
            nn.Linear(ENCODED_DIM, 32), nn.Tanh(), nn.Linear(32, 1),
        )
        nn.init.zeros_(self.residual_head[-1].weight)
        nn.init.zeros_(self.residual_head[-1].bias)

    def initial_hidden(self):
        return torch.zeros((1, RECURRENT_DIM))

    def freeze_for_online(self):
        for name, parameter in self.named_parameters():
            parameter.requires_grad_(name.startswith(ONLINE_PREFIXES))
        self.eval()

    def graph_embeddings(self, graphs: GraphInputs):
        if self.use_dag:
            return self.graph_encoder(graphs.nodes, graphs.adjacency, graphs.edges)
        return (graphs.nodes.new_zeros((*graphs.nodes.shape[:2], EMBED_DIM)),
                graphs.nodes.new_zeros((graphs.nodes.shape[0], EMBED_DIM)))

    def temporal_embeddings(self, states, hidden):
        return self.temporal_encoder(states, hidden, states.new_ones((len(states), 1)))

    def pair_embeddings(self, snapshot: Snapshot, temporal, graph):
        requests, tasks = torch.from_numpy(snapshot.task_indices).T
        node_embeddings, dag_embeddings = graph
        return torch.cat([
            torch.from_numpy(snapshot.features),
            temporal.expand(len(requests), -1),
            node_embeddings[requests, tasks], dag_embeddings[requests],
        ], dim=-1)

    def prior_logits(self, eft, mask):
        # The same P12 fixed score, relative to the common decision time.
        # Finite padding sentinel keeps KL finite and carries zero softmax mass.
        return (-self.eft_scale * eft).masked_fill(~mask, ILLEGAL_LOGIT)

    def score(self, encoded, eft, mask):
        residual = self.residual_head(encoded).squeeze(-1).to(dtype=torch.float64)
        logits = residual + self.prior_logits(eft, mask) if self.use_prior else residual
        logits = logits.masked_fill(~mask, ILLEGAL_LOGIT)
        pooled = (encoded * mask.unsqueeze(-1)).sum(dim=-2) / mask.sum(dim=-1, keepdim=True)
        values = self.value_network(pooled).squeeze(-1)
        return logits, values


@dataclass
class Decision:
    encoded: torch.Tensor
    logits: torch.Tensor
    value: float
    hidden_after: torch.Tensor

    def sample(self, rng):
        probabilities = torch.softmax(self.logits, dim=0).numpy()
        cumulative = np.cumsum(probabilities)
        index = min(int(np.searchsorted(cumulative, rng.random(), side="right")), len(cumulative) - 1)
        log_probability = float(torch.log_softmax(self.logits, dim=0)[index])
        return index, log_probability


@torch.no_grad()
def evaluate(policy, snapshot, hidden, graph_embedding):
    temporal, next_hidden = policy.temporal_embeddings(torch.from_numpy(snapshot.state)[None], hidden[None])
    encoded = policy.pair_embeddings(snapshot, temporal[0], graph_embedding)
    eft = torch.from_numpy(snapshot.eft_seconds)
    logits, value = policy.score(encoded, eft, torch.ones_like(eft, dtype=torch.bool))
    if not torch.isfinite(logits).all() or not torch.isfinite(value):
        raise FloatingPointError("Nonfinite policy output")
    return Decision(encoded, logits, float(value), next_hidden[0])


def knowledge_kl(policy, logits, eft, mask):
    """EFT knowledge penalty, KL(current policy || EFT prior)."""
    return mean_kl_from_logits(logits, policy.prior_logits(eft, mask))


def version_kl(candidate_logits, active_logits):
    """Version screen, KL(candidate policy || active policy)."""
    return mean_kl_from_logits(candidate_logits[None], active_logits[None])


def parameter_hash(policy, *, trunk_only=False):
    digest = hashlib.sha256()
    digest.update(repr((policy.use_prior, policy.use_dag, policy.eft_scale)).encode("ascii"))
    for name, tensor in sorted(policy.state_dict().items()):
        if trunk_only and name.startswith(ONLINE_PREFIXES):
            continue
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(repr((name, array.shape, array.dtype.str)).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()
