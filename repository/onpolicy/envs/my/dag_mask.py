"""
DAG 感知动作掩码
参考技术设计文档 §4.4

Mask-audit (2026-10-27, setting C): the two hard rules below (overload edge,
late-critical cloud ban) block actions that still meet the deadline in ~100% of
observed cases under HEFT rollouts. Optional env flag --dag_mask_deadline_gate
re-opens such actions in MecWorld._apply_dag_mask (default off = legacy).

Soft mode (--dag_mask_mode soft): do NOT zero actions. Instead expose the same
constraint signals as continuous per-action features for a learnable logit bias
(see compute_soft_dag_features / R_Actor soft_dag_head).
"""
import numpy as np
from typing import List, Dict, Optional
from .dag_workflow import SubTask, DAGWorkflow
from .critical_path import get_urgency_scores

# Per-action soft features:
# 0 pred_match, 1 eft_slack, 2 load, 3 overload_flag, 4 late_cloud_ban, 5 is_critical
SOFT_DAG_FEAT_DIM = 6


def compute_dag_mask(
    base_mask: np.ndarray,
    subtask: Optional[SubTask],
    workflow: Optional[DAGWorkflow],
    num_servers: int,
    num_clouds: int,
    server_loads: Optional[List[float]] = None,
    load_threshold: float = 0.8,
) -> np.ndarray:
    """
    计算 DAG 感知的动作掩码

    Args:
        base_mask: 基础掩码 (来自通信范围)  [local(1), edges(M), clouds(C)]
        subtask: 当前要调度的子任务 (None = 原子任务，使用基础掩码)
        workflow: 子任务所属的工作流
        num_servers: 边缘服务器数量
        num_clouds: 云服务器数量
        server_loads: 各服务器归一化负载 [0,1]
        load_threshold: 过载阈值

    Returns:
        refined_mask: 优化后的掩码
    """
    mask = base_mask.copy()
    total_actions = num_servers + num_clouds + 1  # local + edges + clouds

    if subtask is None or workflow is None:
        # 原子任务，使用基础掩码
        return mask

    # --- 1. 数据局部性优化 ---
    # 查看前驱子任务的执行位置，优先同一设备
    pred_placements = []
    for pred_id in subtask.predecessors:
        pred = workflow.tasks.get(pred_id)
        if pred and pred.placement >= 0:
            pred_placements.append(pred.placement)

    # 如果所有前驱都在同一个设备上，强化该设备的优先级（不是掩码强制）
    # 这里只做禁止级别的掩码，数据局部性偏好由奖励和策略网络处理

    # --- 2. 关键路径约束 ---
    # 对于关键路径上的任务，禁止过载的服务器
    if subtask.is_critical and server_loads is not None:
        for si in range(num_servers):
            if server_loads[si] > load_threshold:
                mask[si + 1] = 0  # 禁止过载边缘

    # --- 3. 截止时间约束 ---
    # 如果工作流剩余时间紧迫且此任务是关键任务，偏好低延迟选项
    # （禁止云，因为云有额外回程延迟）
    if subtask.is_critical and workflow.deadline > 0:
        progress = workflow.get_progress()
        if progress > 0.5:  # 后半段更严格
            remaining_tasks = sum(1 for t in workflow.tasks.values() if not t.is_done)
            if remaining_tasks <= 2 and subtask.is_critical:
                # 最后几个关键任务，禁止云（延迟太高）
                for ci in range(num_clouds):
                    mask[num_servers + 1 + ci] = 0

    # 确保至少有一个可选动作
    if mask.sum() == 0:
        mask[0] = 1  # 本地兜底

    return mask


def _pred_placements(subtask: SubTask, workflow: DAGWorkflow) -> List[int]:
    out = []
    for pred_id in subtask.predecessors:
        pred = workflow.tasks.get(pred_id)
        if pred is not None and getattr(pred, "placement", -1) >= 0:
            out.append(int(pred.placement))
    return out


def _late_critical_cloud_active(subtask: SubTask, workflow: DAGWorkflow) -> bool:
    if not getattr(subtask, "is_critical", False):
        return False
    if getattr(workflow, "deadline", 0) <= 0:
        return False
    progress = float(workflow.get_progress())
    if progress <= 0.5:
        return False
    remaining = sum(1 for t in workflow.tasks.values() if not t.is_done)
    return remaining <= 2


def compute_soft_dag_features(
    base_mask: np.ndarray,
    subtask: Optional[SubTask],
    workflow: Optional[DAGWorkflow],
    num_servers: int,
    num_clouds: int,
    server_loads: Optional[List[float]] = None,
    cloud_load: float = 0.0,
    efts: Optional[np.ndarray] = None,
    deadline: float = 0.0,
    load_threshold: float = 0.8,
) -> np.ndarray:
    """
    Soft DAG constraint features — never zeros actions.

    Returns float32 array [n_actions, SOFT_DAG_FEAT_DIM]. All zeros when there
    is no DAG subtask (atomic / idle), so the learnable head stays near 0.
    """
    n_actions = int(num_servers + num_clouds + 1)
    feats = np.zeros((n_actions, SOFT_DAG_FEAT_DIM), dtype=np.float32)
    if subtask is None or workflow is None:
        return feats

    is_crit = float(bool(getattr(subtask, "is_critical", False)))
    preds = _pred_placements(subtask, workflow)
    late_cloud = _late_critical_cloud_active(subtask, workflow)
    loads = list(server_loads) if server_loads is not None else [0.0] * num_servers
    while len(loads) < num_servers:
        loads.append(0.0)
    c_load = float(np.clip(cloud_load, 0.0, 1.0))
    dl = float(deadline) if deadline and np.isfinite(deadline) else float(getattr(workflow, "deadline", 0.0) or 0.0)
    scale = max(dl, 1.0)

    for a in range(n_actions):
        # 0: predecessor placement match (locality prior; previously dead hard-rule code)
        if preds and a in preds:
            feats[a, 0] = 1.0
        # 1: EFT slack to deadline (positive => projected finish before deadline)
        if efts is not None and a < len(efts):
            eft = float(efts[a])
            if np.isfinite(eft) and eft > 0 and dl > 0:
                feats[a, 1] = float(np.tanh((dl - eft) / scale))
        # 2: device load
        if a == 0:
            feats[a, 2] = 0.0
        elif 1 <= a <= num_servers:
            feats[a, 2] = float(np.clip(loads[a - 1], 0.0, 1.0))
        else:
            feats[a, 2] = c_load
        # 3: overload flag (legacy hard rule trigger, soft signal only)
        if is_crit and 1 <= a <= num_servers and loads[a - 1] > load_threshold:
            feats[a, 3] = 1.0
        # 4: late-critical cloud ban trigger (soft)
        if late_cloud and a > num_servers:
            feats[a, 4] = 1.0
        # 5: critical-path flag
        feats[a, 5] = is_crit
        # Keep base-unavailable actions unmarked for locality/slack learning;
        # policy still hard-masks via communication avail_action.
        if base_mask is not None and a < len(base_mask) and base_mask[a] == 0:
            feats[a, 0] = 0.0
            feats[a, 1] = 0.0

    return feats
