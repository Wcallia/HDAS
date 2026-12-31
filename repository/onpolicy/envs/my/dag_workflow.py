"""
DAG 工作流数据结构：SubTask, DAGWorkflow, WorkflowManager
用于 AMLAS-HD 中 DAG 任务调度建模
"""
import time
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Set
import networkx as nx
import numpy as np


@dataclass
class SubTask:
    """DAG中的子任务节点"""
    task_id: str                         # 唯一标识 (e.g. "wf0-t3")
    workflow_id: str                     # 所属工作流ID
    compute_workload: float              # 计算量 (CPU cycles)
    input_size: float                    # 输入数据大小 (KB)
    output_size: float                   # 输出数据大小 (KB)
    predecessors: List[str] = field(default_factory=list)   # 前驱子任务ID
    successors: List[str] = field(default_factory=list)     # 后继子任务ID
    status: str = 'pending'              # pending / ready / running / finished / failed
    placement: int = -1                  # 执行位置 (-1=未分配, 0=local, 1~M=edge, M+1...=cloud)
    start_time: float = 0.0
    finish_time: float = 0.0
    # 用于关键路径分析
    est: float = 0.0                     # 最早开始时间
    lst: float = float('inf')            # 最晚开始时间
    is_critical: bool = False            # 是否在关键路径上

    @property
    def is_ready(self) -> bool:
        """当所有前驱任务完成时，子任务就绪"""
        return self.status == 'ready'

    @property
    def is_done(self) -> bool:
        return self.status in ('finished', 'failed')


class DAGWorkflow:
    """DAG工作流：管理子任务的依赖关系和执行状态"""

    def __init__(self, workflow_id: str, dag: nx.DiGraph,
                 deadline: float, priority: int = 1):
        self.workflow_id = workflow_id
        self.dag = dag                  # networkx DiGraph，节点为 task_id
        self.deadline = deadline        # 端到端截止时间
        self.priority = priority
        self.create_time = 0.0
        self.complete_time = 0.0
        self.status = 'active'          # active / completed / failed

        # task_id -> SubTask 映射
        self.tasks: Dict[str, SubTask] = {}
        for node in dag.nodes():
            task_data = dag.nodes[node]
            preds = [str(p) for p in dag.predecessors(node)]
            succs = [str(s) for s in dag.successors(node)]
            self.tasks[str(node)] = SubTask(
                task_id=str(node),
                workflow_id=workflow_id,
                compute_workload=task_data.get('compute_workload', 1e9),
                input_size=task_data.get('input_size', 500.0),
                output_size=task_data.get('output_size', 200.0),
                predecessors=preds,
                successors=succs,
            )

        # 初始化就绪状态（无前驱的任务）
        self._update_ready_tasks()

    def _update_ready_tasks(self):
        """更新就绪任务状态"""
        for tid, task in self.tasks.items():
            if task.status == 'pending':
                all_preds_done = all(
                    self.tasks[p].status == 'finished'
                    for p in task.predecessors
                )
                if all_preds_done:
                    task.status = 'ready'

    def get_ready_tasks(self) -> List[SubTask]:
        """返回所有就绪的子任务"""
        return [t for t in self.tasks.values() if t.status == 'ready']

    def get_pending_tasks(self) -> List[SubTask]:
        """返回所有等待中的子任务"""
        return [t for t in self.tasks.values() if t.status == 'pending']

    def mark_task_running(self, task_id: str, placement: int, start_time: float):
        """将子任务标记为运行中"""
        task = self.tasks[task_id]
        assert task.status == 'ready', f"Task {task_id} is {task.status}, not ready"
        task.status = 'running'
        task.placement = placement
        task.start_time = start_time

    def mark_task_finished(self, task_id: str, finish_time: float):
        """将子任务标记为完成，并更新后继任务的就绪状态"""
        task = self.tasks[task_id]
        task.status = 'finished'
        task.finish_time = finish_time
        self._update_ready_tasks()

        # 检查工作流是否全部完成
        if all(t.status == 'finished' for t in self.tasks.values()):
            self.status = 'completed'
            self.complete_time = finish_time

    def mark_task_failed(self, task_id: str):
        """将子任务标记为失败，整个工作流标记为失败"""
        task = self.tasks[task_id]
        task.status = 'failed'
        self.status = 'failed'

    def is_complete(self) -> bool:
        return self.status == 'completed'

    def is_failed(self) -> bool:
        return self.status == 'failed'

    def get_makespan(self) -> float:
        """计算实际makespan"""
        if not self.is_complete():
            return float('inf')
        max_finish = max(t.finish_time for t in self.tasks.values())
        return max_finish - self.create_time

    def get_progress(self) -> float:
        """返回完成进度 [0, 1]"""
        total = len(self.tasks)
        if total == 0:
            return 1.0
        finished = sum(1 for t in self.tasks.values() if t.status == 'finished')
        return finished / total

    def get_data_transfer_size(self, task_id: str) -> float:
        """计算子任务从前驱获取数据的总传输量"""
        task = self.tasks[task_id]
        total = 0.0
        for pred_id in task.predecessors:
            pred = self.tasks[pred_id]
            # 如果前驱不在同一设备上，需要传输数据
            if pred.placement != task.placement and pred.placement >= 0 and task.placement >= 0:
                total += pred.output_size
        return total

    def get_topological_order(self) -> List[str]:
        """返回拓扑排序"""
        return list(nx.topological_sort(self.dag))

    def get_feature_vector(self) -> np.ndarray:
        """工作流级别特征向量（用于观测）"""
        total = len(self.tasks)
        progress = self.get_progress()
        num_ready = len(self.get_ready_tasks())
        remaining_deadline = max(0.0, self.deadline - self.complete_time) if self.complete_time > 0 else self.deadline
        return np.array([
            total / 20.0,           # 归一化子任务数
            progress,               # 完成进度
            num_ready / max(total, 1),  # 就绪任务比例
            remaining_deadline / 5.0,   # 归一化剩余deadline
            float(self.priority) / 3.0, # 归一化优先级
        ], dtype=np.float32)


class WorkflowManager:
    """管理多个并发工作流"""

    def __init__(self):
        self.active_workflows: Dict[str, DAGWorkflow] = {}
        self.completed_workflows: List[DAGWorkflow] = []
        self.failed_workflows: List[DAGWorkflow] = []
        self._workflow_counter = 0

        # 全局统计 (跨回合使用)
        self.history_completed = 0
        self.history_failed = 0
        self.history_makespans = []
        self.history_deadline_met = 0

    def add_workflow(self, workflow: DAGWorkflow):
        """添加新工作流"""
        self.active_workflows[workflow.workflow_id] = workflow

    def remove_workflow(self, workflow_id: str):
        """移除工作流（完成或失败后）"""
        if workflow_id in self.active_workflows:
            wf = self.active_workflows.pop(workflow_id)
            if wf.is_complete():
                self.completed_workflows.append(wf)
            elif wf.is_failed():
                self.failed_workflows.append(wf)

    def get_all_ready_tasks(self) -> List[SubTask]:
        """获取所有活跃工作流中的就绪子任务"""
        ready = []
        for wf in self.active_workflows.values():
            ready.extend(wf.get_ready_tasks())
        return ready

    def get_workflow_for_task(self, task_id: str) -> Optional[DAGWorkflow]:
        """根据 task_id 找到对应的工作流"""
        for wf in self.active_workflows.values():
            if task_id in wf.tasks:
                return wf
        return None

    def cleanup_finished(self):
        """清理已完成/失败的工作流"""
        to_remove = []
        for wf_id, wf in self.active_workflows.items():
            if wf.is_complete() or wf.is_failed():
                to_remove.append(wf_id)
        for wf_id in to_remove:
            self.remove_workflow(wf_id)

    def get_stats(self) -> dict:
        """获取统计信息"""
        completed_makespans = [wf.get_makespan() for wf in self.completed_workflows]
        deadline_met = sum(1 for wf in self.completed_workflows if wf.get_makespan() <= wf.deadline)
        return {
            'active': len(self.active_workflows),
            'completed': len(self.completed_workflows),
            'failed': len(self.failed_workflows),
            'avg_makespan': np.mean(completed_makespans) if completed_makespans else 0.0,
            'deadline_meet_rate': deadline_met / max(len(self.completed_workflows), 1),
        }

    def reset(self):
        """重置管理器：先将当前回合数据归档到全局历史，再清理当前缓存"""
        self.history_completed += len(self.completed_workflows)
        self.history_failed += len(self.failed_workflows)
        self.history_makespans.extend([wf.get_makespan() for wf in self.completed_workflows])
        self.history_deadline_met += sum(1 for wf in self.completed_workflows if wf.get_makespan() <= wf.deadline)

        self.active_workflows.clear()
        self.completed_workflows.clear()
        self.failed_workflows.clear()
        # _workflow_counter 不重置，确保工作流的全局唯一性

    def get_total_stats(self) -> dict:
        """获取整个训练过程的全局历史统计信息"""
        total_completed = self.history_completed + len(self.completed_workflows)
        total_failed = self.history_failed + len(self.failed_workflows)
        all_makespans = self.history_makespans + [wf.get_makespan() for wf in self.completed_workflows]
        all_deadline_met = self.history_deadline_met + sum(1 for wf in self.completed_workflows if wf.get_makespan() <= wf.deadline)
        
        return {
            'total_completed': total_completed,
            'total_failed': total_failed,
            'total_avg_makespan': np.mean(all_makespans) if all_makespans else 0.0,
            'total_deadline_meet_rate': all_deadline_met / max(total_completed, 1),
        }

    def next_workflow_id(self) -> str:
        """生成下一个工作流ID"""
        wf_id = f"wf-{self._workflow_counter}"
        self._workflow_counter += 1
        return wf_id
