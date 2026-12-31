"""
关键路径分析模块：EST/LST 计算 + 关键任务识别
参考技术设计文档 §4.2
"""
import networkx as nx
import numpy as np
from typing import Dict, List, Tuple, Optional


def compute_critical_path(dag: nx.DiGraph,
                          task_exec_times: Dict[str, float],
                          data_transfer_times: Optional[Dict[tuple, float]] = None
                          ) -> Tuple[List[str], Dict[str, float], Dict[str, float]]:
    """
    计算 DAG 的关键路径

    Args:
        dag: networkx DiGraph
        task_exec_times: {task_id: 预估执行时间}
        data_transfer_times: {(src, dst): 数据传输时间} (可选)

    Returns:
        critical_path: 关键路径上的任务ID列表
        est: {task_id: 最早开始时间}
        lst: {task_id: 最晚开始时间}
    """
    topo_order = list(nx.topological_sort(dag))

    if not topo_order:
        return [], {}, {}

    # --- 前向传播: 计算 EST ---
    est = {}
    for node in topo_order:
        exec_t = task_exec_times.get(node, 0.0)
        pred_finishes = []
        for pred in dag.predecessors(node):
            pred_exec = task_exec_times.get(pred, 0.0)
            transfer = 0.0
            if data_transfer_times and (pred, node) in data_transfer_times:
                transfer = data_transfer_times[(pred, node)]
            pred_finishes.append(est[pred] + pred_exec + transfer)

        est[node] = max(pred_finishes) if pred_finishes else 0.0

    # 计算总 makespan
    makespan = max(est[n] + task_exec_times.get(n, 0.0) for n in topo_order)

    # --- 反向传播: 计算 LST ---
    lst = {}
    for node in reversed(topo_order):
        exec_t = task_exec_times.get(node, 0.0)
        succ_starts = []
        for succ in dag.successors(node):
            transfer = 0.0
            if data_transfer_times and (node, succ) in data_transfer_times:
                transfer = data_transfer_times[(node, succ)]
            succ_starts.append(lst[succ] - transfer)

        if succ_starts:
            lst[node] = min(succ_starts) - exec_t
        else:
            # 终端节点
            lst[node] = makespan - exec_t

    # --- 识别关键任务 (EST ≈ LST) ---
    eps = 1e-6
    critical_tasks = [n for n in topo_order if abs(est[n] - lst[n]) < eps]

    # --- 构建关键路径（按拓扑序连续的关键任务链）---
    critical_path = _build_critical_chain(dag, critical_tasks, topo_order)

    return critical_path, est, lst


def _build_critical_chain(dag: nx.DiGraph, critical_tasks: List[str],
                          topo_order: List[str]) -> List[str]:
    """从关键任务中提取最长关键路径链"""
    if not critical_tasks:
        return []

    critical_set = set(critical_tasks)
    # 通过简单过滤保持拓扑顺序
    return [t for t in topo_order if t in critical_set]


def compute_slack(est: Dict[str, float], lst: Dict[str, float]) -> Dict[str, float]:
    """计算每个任务的松弛时间 (slack = LST - EST)"""
    return {node: lst[node] - est[node] for node in est}


def get_urgency_scores(dag: nx.DiGraph,
                       task_exec_times: Dict[str, float],
                       deadline: float) -> Dict[str, float]:
    """
    计算每个子任务的紧迫度分数（用于动作掩码和优先级调度）

    urgency = 1 - (slack / deadline)
    值越高越紧迫
    """
    _, est, lst = compute_critical_path(dag, task_exec_times)
    slacks = compute_slack(est, lst)
    scores = {}
    for node in dag.nodes():
        s = slacks.get(node, 0.0)
        scores[node] = 1.0 - min(s / max(deadline, 1e-6), 1.0)
    return scores
