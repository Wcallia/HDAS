"""
GNN(GAT) DAG 编码器 - 纯 PyTorch 实现
参考技术设计文档 §4.1

不依赖 torch_geometric，使用邻接矩阵实现消息传递
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Iterable, Optional


class GATLayer(nn.Module):
    """
    Graph Attention Network 单层 (纯 PyTorch 实现)

    输入: node features [N, F_in], adjacency matrix [N, N]
    输出: node features [N, F_out]
    """

    def __init__(self, in_features: int, out_features: int,
                 num_heads: int = 4, dropout: float = 0.1,
                 concat: bool = True, residual: bool = True,
                 use_edge_features: bool = True):
        super(GATLayer, self).__init__()
        # H-DAS revision: use_edge_features=False reproduces the pre-revision
        # GAT (no edge_fc / a_e parameters) so old checkpoints still load.
        self.use_edge_features = use_edge_features
        self.in_features = in_features
        self.out_features = out_features
        self.num_heads = num_heads
        self.concat = concat
        self.residual = residual

        # 每个 head 的线性变换
        self.W = nn.Linear(in_features, out_features * num_heads, bias=False)
        # 注意力参数 a = [a_l || a_r]
        self.a_l = nn.Parameter(torch.zeros(num_heads, out_features))
        self.a_r = nn.Parameter(torch.zeros(num_heads, out_features))
        if use_edge_features:
            self.edge_fc = nn.Linear(1, out_features * num_heads, bias=False)
            self.a_e = nn.Parameter(torch.zeros(num_heads, out_features))
        nn.init.xavier_uniform_(self.a_l.data)
        nn.init.xavier_uniform_(self.a_r.data)
        if use_edge_features:
            nn.init.xavier_uniform_(self.a_e.data)

        self.leaky_relu = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(dropout)

        if residual:
            target_dim = out_features * num_heads if concat else out_features
            if in_features != target_dim:
                self.res_fc = nn.Linear(in_features, target_dim, bias=False)
            else:
                self.res_fc = None
        else:
            self.res_fc = None

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.W.weight.data)
        if self.use_edge_features:
            nn.init.xavier_uniform_(self.edge_fc.weight.data)

    def forward(self, x, adj, edge_features=None, return_attention=False):
        # Leading dimensions are independent graphs; no cross-sample edges.
        n = x.shape[-2]
        h = self.W(x).reshape(*x.shape[:-1], self.num_heads, self.out_features)
        left = (h * self.a_l).sum(-1)
        right = (h * self.a_r).sum(-1)
        scores = left.unsqueeze(-2) + right.unsqueeze(-3)
        if self.use_edge_features:
            if edge_features is None:
                edge_features = x.new_zeros(*adj.shape, 1)
            edge_h = self.edge_fc(edge_features).reshape(*adj.shape, self.num_heads, self.out_features)
            scores = scores + (edge_h * self.a_e).sum(-1)
        scores = self.leaky_relu(scores).masked_fill(adj.unsqueeze(-1) == 0, -1e9)
        alpha = self.dropout(F.softmax(scores, dim=-2))
        out = torch.einsum('...ijh,...jhf->...ihf', alpha, h)
        out = out.flatten(-2) if self.concat else out.mean(-2)
        if self.residual:
            out = out + (self.res_fc(x) if self.res_fc is not None else x)
        return (out, scores, alpha) if return_attention else out


class DAGEncoder(nn.Module):
    """
    使用 GAT 编码 DAG 结构

    输入: 子任务特征 + DAG 邻接矩阵
    输出: 每个子任务的嵌入向量、工作流级别嵌入
    """

    def __init__(self, node_feat_dim: int = 7, hidden_dim: int = 64,
                 output_dim: int = 64, num_heads: int = 4,
                 num_layers: int = 2, dropout: float = 0.1,
                 use_edge_features: bool = True):
        super(DAGEncoder, self).__init__()
        self.use_edge_features = use_edge_features

        self.node_feat_dim = node_feat_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        # 输入映射
        self.input_fc = nn.Linear(node_feat_dim, hidden_dim)

        # GAT 层
        self.gat_layers = nn.ModuleList()
        for i in range(num_layers):
            in_dim = hidden_dim if i == 0 else hidden_dim * num_heads
            self.gat_layers.append(
                GATLayer(in_dim, hidden_dim, num_heads=num_heads,
                         dropout=dropout, concat=(i < num_layers - 1),
                         residual=True, use_edge_features=use_edge_features)
            )

        # 输出映射
        final_dim = hidden_dim * num_heads if num_layers > 1 else hidden_dim
        # 最后一层不 concat, 输出 hidden_dim
        self.output_fc = nn.Linear(hidden_dim, output_dim)

        # 工作流级别的聚合
        self.graph_pool = nn.Sequential(
            nn.Linear(output_dim, output_dim),
            nn.ReLU(),
        )

    def forward(self, node_features, adj, edge_features=None, node_mask=None):
        n = node_features.shape[-2]
        if node_mask is None:
            node_mask = torch.ones_like(node_features[..., 0])
        valid = node_mask.bool()
        adjacency = (adj > 0) & valid.unsqueeze(-1) & valid.unsqueeze(-2)
        # Padding gets self loops to keep softmax finite, but never enters pooling
        # or the neighborhood of a real node.
        adjacency = adjacency | torch.eye(n, dtype=torch.bool, device=adj.device)
        h = F.relu(self.input_fc(node_features))
        for gat in self.gat_layers:
            h = F.elu(gat(h, adjacency, edge_features))
        embeddings = self.output_fc(h)
        scores = embeddings.mean(-1).masked_fill(~valid, -1e9)
        weights = F.softmax(scores, dim=-1) * node_mask
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
        graph = self.graph_pool((weights.unsqueeze(-1) * embeddings).sum(-2))
        graph = graph * valid.any(-1, keepdim=True)
        return embeddings * node_mask.unsqueeze(-1), graph

    @staticmethod
    def workflow_to_subtasks(workflow_or_subtasks) -> list:
        """Return subtasks in DAG topological order from a workflow or subtask iterable."""
        if workflow_or_subtasks is None:
            raise ValueError("DAGEncoder received None instead of a workflow or subtask list")

        if hasattr(workflow_or_subtasks, "tasks"):
            workflow = workflow_or_subtasks
            tasks = getattr(workflow, "tasks")
            if not tasks:
                raise ValueError("DAG workflow has no tasks")

            if hasattr(workflow, "get_topological_order"):
                order = workflow.get_topological_order()
                return [tasks[str(task_id)] for task_id in order if str(task_id) in tasks]

            return list(tasks.values())

        if isinstance(workflow_or_subtasks, Iterable):
            subtasks = list(workflow_or_subtasks)
            if subtasks:
                return subtasks

        raise ValueError("DAGEncoder could not extract subtasks from the provided input")

    @staticmethod
    def build_node_features(workflow_or_subtasks, max_nodes: int = 20) -> tuple:
        """
        Build node features, adjacency, and edge data features from a DAGWorkflow or a subtask list.

        Args:
            workflow_or_subtasks: DAGWorkflow or iterable of SubTask objects in topological order.
            max_nodes: maximum node count used for padding.

        Returns:
            node_features: [max_nodes, 7] tensor
            adj: [max_nodes, max_nodes] tensor
            edge_features: [max_nodes, max_nodes, 1] tensor, normalized d_{x,y}
            mask: [max_nodes] tensor (1=valid node, 0=padding)
        """
        subtask_list = DAGEncoder.workflow_to_subtasks(workflow_or_subtasks)
        N = len(subtask_list)
        if N == 0:
            raise ValueError("DAGEncoder received an empty subtask list")
        actual_N = min(N, max_nodes)

        # Node features: [compute_workload, input_size, output_size, num_preds, num_succs, is_critical, status]
        feats = np.zeros((max_nodes, 7), dtype=np.float32)
        adj = np.zeros((max_nodes, max_nodes), dtype=np.float32)
        edge_features = np.zeros((max_nodes, max_nodes, 1), dtype=np.float32)
        mask = np.zeros(max_nodes, dtype=np.float32)

        tid_to_idx = {}
        for idx, task in enumerate(subtask_list[:actual_N]):
            missing = [name for name in ("task_id", "compute_workload", "input_size", "output_size", "predecessors", "successors")
                       if not hasattr(task, name)]
            if missing:
                raise ValueError(f"SubTask object is missing required fields: {missing}")
            tid_to_idx[str(task.task_id)] = idx
            feats[idx] = [
                task.compute_workload / 5e9,
                task.input_size / 1500.0,
                task.output_size / 500.0,
                len(task.predecessors) / 5.0,
                len(task.successors) / 5.0,
                float(getattr(task, "is_critical", False)),
                {'pending': 0, 'ready': 0.25, 'running': 0.5, 'finished': 0.75, 'failed': 1.0}.get(getattr(task, "status", "pending"), 0),
            ]
            mask[idx] = 1.0

        for task in subtask_list[:actual_N]:
            src_idx = tid_to_idx[str(task.task_id)]
            for succ_id in task.successors:
                dst_idx = tid_to_idx.get(str(succ_id))
                if dst_idx is not None:
                    adj[src_idx][dst_idx] = 1.0
                    edge_features[src_idx][dst_idx][0] = float(getattr(task, "output_size", 0.0)) / 500.0

        return (
            torch.FloatTensor(feats),
            torch.FloatTensor(adj),
            torch.FloatTensor(edge_features),
            torch.FloatTensor(mask),
        )
