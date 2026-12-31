"""
DAG 生成器：支持 4 种 DAG 拓扑类型
参考技术设计文档 §7.2
"""
import numpy as np
import networkx as nx
from typing import Optional
from .dag_workflow import DAGWorkflow, WorkflowManager


class DAGGenerator:
    """DAG工作流生成器"""

    def __init__(self,
                 compute_range=(0.5e9, 5.0e9),   # CPU cycles 范围
                 input_range=(200.0, 1500.0),     # KB
                 output_range=(50.0, 500.0),      # KB
                 deadline_slack=5.0,               # deadline = critical_path * slack
                 reference_frequency=10.0e9,       # maximum configured edge frequency
                 deadline_range=(1.0, 10.0),        # seconds
                 seed: Optional[int] = None):
        self.compute_range = compute_range
        self.input_range = input_range
        self.output_range = output_range
        self.deadline_slack = deadline_slack
        self.reference_frequency = reference_frequency
        self.deadline_range = deadline_range
        self.rng = np.random.RandomState(seed)

    def _random_task_attrs(self) -> dict:
        """为子任务节点生成随机属性"""
        return {
            'compute_workload': self.rng.uniform(*self.compute_range),
            'input_size': self.rng.uniform(*self.input_range),
            'output_size': self.rng.uniform(*self.output_range),
        }

    def _estimate_critical_path_length(self, dag: nx.DiGraph, ref_freq: Optional[float] = None) -> float:
        """估计关键路径长度（以参考频率计算）"""
        ref_freq = self.reference_frequency if ref_freq is None else ref_freq
        topo_order = list(nx.topological_sort(dag))
        est = {}  # 最早开始时间
        for node in topo_order:
            compute = dag.nodes[node].get('compute_workload', 1e9)
            exec_time = compute / ref_freq
            pred_finishes = [est[p] + dag.nodes[p].get('compute_workload', 1e9) / ref_freq
                             for p in dag.predecessors(node)]
            est[node] = max(pred_finishes) if pred_finishes else 0.0

        # 关键路径长度 = max(所有节点的 EST + 执行时间)
        max_finish = max(est[n] + dag.nodes[n].get('compute_workload', 1e9) / ref_freq
                         for n in topo_order)
        return max_finish

    def generate_pipeline(self, num_tasks: int) -> nx.DiGraph:
        """
        生成 Pipeline DAG: t0 -> t1 -> t2 -> ... -> t_{n-1}
        串行依赖链
        """
        dag = nx.DiGraph()
        for i in range(num_tasks):
            dag.add_node(f"t{i}", **self._random_task_attrs())
        for i in range(num_tasks - 1):
            dag.add_edge(f"t{i}", f"t{i+1}")
        return dag

    def generate_fork_join(self, num_tasks: int) -> nx.DiGraph:
        """
        生成 Fork-Join DAG:
             t0 (fork)
           / | \\ ...
         t1  t2  t3 ... t_{n-2}  (parallel)
           \\ | / ...
            t_{n-1} (join)
        """
        dag = nx.DiGraph()
        assert num_tasks >= 3, "Fork-Join needs at least 3 tasks"
        # fork 节点
        dag.add_node("t0", **self._random_task_attrs())
        # parallel 节点
        parallel_count = num_tasks - 2
        for i in range(1, parallel_count + 1):
            dag.add_node(f"t{i}", **self._random_task_attrs())
            dag.add_edge("t0", f"t{i}")
        # join 节点
        join_id = f"t{num_tasks - 1}"
        dag.add_node(join_id, **self._random_task_attrs())
        for i in range(1, parallel_count + 1):
            dag.add_edge(f"t{i}", join_id)
        return dag

    def generate_tree(self, num_tasks: int, branching_factor: int = 2) -> nx.DiGraph:
        """
        生成 Tree DAG (多叉树结构)
        """
        dag = nx.DiGraph()
        dag.add_node("t0", **self._random_task_attrs())
        queue = ["t0"]
        count = 1
        while count < num_tasks and queue:
            parent = queue.pop(0)
            for _ in range(branching_factor):
                if count >= num_tasks:
                    break
                child = f"t{count}"
                dag.add_node(child, **self._random_task_attrs())
                dag.add_edge(parent, child)
                queue.append(child)
                count += 1
        return dag

    def generate_general(self, num_tasks: int, edge_prob: float = 0.3) -> nx.DiGraph:
        """
        生成 General DAG (随机DAG)
        使用拓扑层方法：将节点分成若干层，层间按概率连边
        """
        dag = nx.DiGraph()
        # 分层
        num_layers = max(2, num_tasks // 3)
        layers = [[] for _ in range(num_layers)]
        for i in range(num_tasks):
            layer_idx = self.rng.randint(0, num_layers)
            layers[layer_idx].append(i)

        # 确保每层有至少一个节点
        for li in range(num_layers):
            if not layers[li]:
                # 从最大层借一个
                max_layer = max(layers, key=len)
                if len(max_layer) > 1:
                    node = max_layer.pop()
                    layers[li].append(node)

        # 去除空层
        layers = [l for l in layers if l]

        # 添加节点
        for i in range(num_tasks):
            dag.add_node(f"t{i}", **self._random_task_attrs())

        # 层间连边
        for li in range(len(layers) - 1):
            for src in layers[li]:
                for dst in layers[li + 1]:
                    if self.rng.random() < edge_prob:
                        dag.add_edge(f"t{src}", f"t{dst}")

        # 确保 DAG 连通：如果有孤立的入度=0节点（非首层），添加从上一层的边
        for li in range(1, len(layers)):
            for node in layers[li]:
                if dag.in_degree(f"t{node}") == 0:
                    parent = self.rng.choice(layers[li - 1])
                    dag.add_edge(f"t{parent}", f"t{node}")

        return dag

    def generate_workflow(self, dag_type: str, num_tasks: int,
                          deadline_slack: Optional[float] = None,
                          workflow_id: Optional[str] = None) -> DAGWorkflow:
        """
        生成完整的 DAGWorkflow 实例

        Args:
            dag_type: 'pipeline', 'fork_join', 'tree', 'general'
            num_tasks: 子任务数量
            deadline_slack: deadline 宽裕系数（覆盖默认值）
            workflow_id: 工作流ID（默认自动生成）
        """
        generators = {
            'pipeline': self.generate_pipeline,
            'fork_join': self.generate_fork_join,
            'tree': self.generate_tree,
            'general': self.generate_general,
        }
        if dag_type not in generators:
            raise ValueError(f"Unknown DAG type: {dag_type}. Choose from {list(generators.keys())}")

        dag = generators[dag_type](num_tasks)

        # 计算 deadline
        slack = deadline_slack if deadline_slack is not None else self.deadline_slack
        cp_length = self._estimate_critical_path_length(dag)
        deadline = float(np.clip(cp_length * slack, *self.deadline_range))

        if workflow_id is None:
            workflow_id = f"wf-{id(dag) % 10000}"

        return DAGWorkflow(
            workflow_id=workflow_id,
            dag=dag,
            deadline=deadline,
            priority=self.rng.randint(1, 4),
        )

    def generate_random_workflow(self, num_tasks_range=(4, 12),
                                  workflow_id: Optional[str] = None) -> DAGWorkflow:
        """随机选择一种 DAG 类型并生成"""
        dag_type = self.rng.choice(['pipeline', 'fork_join', 'tree', 'general'])
        # fork_join 至少 3 个节点
        min_tasks = 3 if dag_type == 'fork_join' else num_tasks_range[0]
        num_tasks = self.rng.randint(max(min_tasks, num_tasks_range[0]), num_tasks_range[1] + 1)
        return self.generate_workflow(dag_type, num_tasks, workflow_id=workflow_id)
