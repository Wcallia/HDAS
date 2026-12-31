"""
三层奖励函数 (Three-Layer Reward Shaping)
参考论文第四章 §4.5.1

奖励层次：
  R_total = r^task + γ_wf * r^workflow + γ_sys * r^system

  1. 任务级奖励 r^task:  延迟 + 能耗 + 通信开销
  2. 工作流级奖励 r^workflow: 不对称分段函数 (满足/违反 deadline 差异化奖惩)
  3. 系统级奖励 r^system: 吞吐量 + 利用率 - 平均 makespan
"""
import numpy as np
from typing import Optional


# ===== 默认超参数 =====
LAMBDA_E = 0.3          # 能耗权重
LAMBDA_C = 0.2          # 通信开销权重
E_REF = 5.0             # 参考能耗 (J)
T_COMM_MAX = 0.5        # 最大通信时间 (s)
GAMMA_WF = 0.5          # 工作流奖励权重
GAMMA_SYS = 0.3         # 系统奖励权重
WF_REWARD_MEET = 5.0    # deadline 满足时的基础奖励
WF_PENALTY_RATIO = 2.0  # deadline 违反时的惩罚放大系数
SYS_TH_WEIGHT = 10.0    # 吞吐量权重
SYS_MAKESPAN_WEIGHT = 0.1  # 平均 makespan 惩罚权重
SYS_UTIL_WEIGHT = 2.0   # 利用率权重


def compute_task_reward(
    t_actual: float,
    t_deadline: float,
    energy_total: float,
    t_comm: float = 0.0,
    lambda_e: float = LAMBDA_E,
    lambda_c: float = LAMBDA_C,
    e_ref: float = E_REF,
    t_comm_max: float = T_COMM_MAX,
) -> float:
    """
    任务级奖励 (§4.5.1 公式)

    r^task = -t_actual/t_deadline - λ_e * E_total/E_ref - λ_c * t_comm/t_comm_max

    Args:
        t_actual: 任务实际完成时间 (s)
        t_deadline: 任务截止时间 (s)
        energy_total: 总能耗 (J)
        t_comm: 通信时间 (s)
        lambda_e: 能耗惩罚权重
        lambda_c: 通信开销惩罚权重
        e_ref: 参考能耗
        t_comm_max: 最大通信时间

    Returns:
        r_task: float 任务级奖励 (负值为主)
    """
    # 延迟项
    delay_term = -t_actual / max(t_deadline, 1e-6)

    # 能耗项
    energy_term = -lambda_e * energy_total / max(e_ref, 1e-6)

    # 通信开销项 (新增，AMLAS-HD 特有)
    comm_term = -lambda_c * t_comm / max(t_comm_max, 1e-6)

    return delay_term + energy_term + comm_term


def compute_workflow_reward(
    makespan: float,
    deadline: float,
    base_reward: float = WF_REWARD_MEET,
    penalty_ratio: float = WF_PENALTY_RATIO,
) -> float:
    """
    工作流级奖励 (§4.5.1 不对称分段函数)

    满足 deadline:   r_wf = base_reward * (1 - makespan/deadline)
    违反 deadline:   r_wf = -base_reward * penalty_ratio * (makespan/deadline - 1)

    Args:
        makespan: 工作流实际 makespan (s)
        deadline: 工作流截止时间 (s)
        base_reward: 满足 deadline 时的基础奖励
        penalty_ratio: 违反 deadline 时的惩罚放大系数

    Returns:
        r_workflow: float 工作流级奖励
    """
    if deadline <= 0:
        return 0.0

    ratio = makespan / deadline

    if ratio <= 1.0:
        # 满足 deadline — 奖励 (越早完成越好)
        return base_reward * (1.0 - ratio)
    else:
        # 违反 deadline — 惩罚 (超时越多惩罚越重)
        return -base_reward * penalty_ratio * (ratio - 1.0)


def compute_system_reward(
    throughput: float,
    avg_makespan: float,
    utilization: float,
    th_weight: float = SYS_TH_WEIGHT,
    makespan_weight: float = SYS_MAKESPAN_WEIGHT,
    util_weight: float = SYS_UTIL_WEIGHT,
) -> float:
    """
    系统级奖励 (§4.5.1)

    r^system = th_weight * Throughput - makespan_weight * T̄_makespan + util_weight * U

    Args:
        throughput: 单位时间完成工作流数量 (归一化)
        avg_makespan: 平均 makespan (s)
        utilization: 系统资源利用率 [0,1]

    Returns:
        r_system: float 系统级奖励
    """
    return (
        th_weight * throughput
        - makespan_weight * avg_makespan
        + util_weight * utilization
    )


def compute_total_reward(
    r_task: float,
    r_workflow: float = 0.0,
    r_system: float = 0.0,
    gamma_wf: float = GAMMA_WF,
    gamma_sys: float = GAMMA_SYS,
) -> float:
    """
    总奖励组合 (§4.5.1)

    R_total = r^task + γ_wf * r^workflow + γ_sys * r^system

    Args:
        r_task: 任务级奖励
        r_workflow: 工作流级奖励 (原子任务时为 0)
        r_system: 系统级奖励
        gamma_wf: 工作流奖励权重
        gamma_sys: 系统奖励权重

    Returns:
        R_total: float 总奖励
    """
    return r_task + gamma_wf * r_workflow + gamma_sys * r_system


class RewardShaper:
    """
    奖励整形器：封装三层奖励计算逻辑

    用法:
        shaper = RewardShaper()
        reward = shaper.compute(agent, world, workflow=wf)
    """

    def __init__(self,
                 lambda_e: float = LAMBDA_E,
                 lambda_c: float = LAMBDA_C,
                 e_ref: float = E_REF,
                 t_comm_max: float = T_COMM_MAX,
                 gamma_wf: float = GAMMA_WF,
                 gamma_sys: float = GAMMA_SYS,
                 wf_base_reward: float = WF_REWARD_MEET,
                 wf_penalty_ratio: float = WF_PENALTY_RATIO):
        self.lambda_e = lambda_e
        self.lambda_c = lambda_c
        self.e_ref = e_ref
        self.t_comm_max = t_comm_max
        self.gamma_wf = gamma_wf
        self.gamma_sys = gamma_sys
        self.wf_base_reward = wf_base_reward
        self.wf_penalty_ratio = wf_penalty_ratio

    def get_task_reward(self, agent) -> float:
        """计算任务级奖励 r_task（公开方法）"""
        t_actual = float(agent.state.time_cur) if agent.state.time_cur else 0.0
        t_deadline = float(agent.state.task_delay_tol) if agent.state.task_delay_tol else 1.0
        energy_total = float(agent.state.epi_energy) if agent.state.epi_energy else 0.0
        t_comm = 0.0
        if hasattr(agent, 'last_comm_time'):
            t_comm = float(agent.last_comm_time)
        return compute_task_reward(
            t_actual, t_deadline, energy_total, t_comm,
            self.lambda_e, self.lambda_c, self.e_ref, self.t_comm_max
        )

    def get_workflow_reward(self, agent, workflow=None) -> float:
        """计算工作流级奖励 r_workflow（公开方法）"""
        if workflow is not None and workflow.is_complete():
            makespan = workflow.get_makespan()
            return compute_workflow_reward(
                makespan, workflow.deadline,
                self.wf_base_reward, self.wf_penalty_ratio
            )
        return 0.0

    def get_system_reward(self, world) -> float:
        """计算系统级奖励 r_system（公开方法）"""
        throughput = self._compute_throughput(world)
        avg_makespan = self._compute_avg_makespan(world)
        utilization = self._compute_utilization(world)
        return compute_system_reward(throughput, avg_makespan, utilization)

    def compute(self, agent, world, workflow=None) -> float:
        """
        根据 agent 状态和 world 信息计算三层奖励

        Args:
            agent: MecAgent 实例
            world: MecWorld 实例
            workflow: DAGWorkflow 实例 (如果是 DAG 任务)

        Returns:
            R_total: float 总奖励
        """
        r_task = self.get_task_reward(agent)
        r_workflow = self.get_workflow_reward(agent, workflow)
        r_system = self.get_system_reward(world)

        # 将分离的奖励保存到 agent 状态中，以便向外传递
        agent.state.r_task = r_task
        agent.state.r_workflow = r_workflow
        agent.state.r_system = r_system

        # --- 组合 ---
        return compute_total_reward(r_task, r_workflow, r_system,
                                    self.gamma_wf, self.gamma_sys)
    @staticmethod
    def _compute_throughput(world) -> float:
        """计算归一化吞吐量"""
        if not hasattr(world, 'workflow_manager') or world.workflow_manager is None:
            # 非 DAG 模式：用完成任务数近似
            total_completed = 0
            for s in world.servers:
                total_completed += len(s.priority_server.completed_tasks)
            for c in getattr(world, 'clouds', []):
                total_completed += len(c.priority_server.completed_tasks)
            return float(total_completed) / max(world.time, 1)  # 归一化
        else:
            wm = world.workflow_manager
            return float(len(wm.completed_workflows)) / max(world.time, 1)

    @staticmethod
    def _compute_avg_makespan(world) -> float:
        """计算平均延迟"""
        if not hasattr(world, 'workflow_manager') or world.workflow_manager is None:
            times = []
            for agent in world.agents:
                if agent.state.time_cur is not None:
                    times.append(float(agent.state.time_cur))
            return float(np.mean(times)) if times else 0.0
        else:
            wm = world.workflow_manager
            makespans = [wf.get_makespan() for wf in wm.completed_workflows
                         if wf.get_makespan() < float('inf')]
            return float(np.mean(makespans)) if makespans else 0.0

    @staticmethod
    def _compute_utilization(world) -> float:
        """计算系统资源利用率"""
        total_load = 0.0
        total_capacity = 0.0
        for s in world.servers:
            q_len = sum(len(q) for q in s.priority_server.priority_queues.values())
            total_load += q_len
            total_capacity += 20.0  # 假设最大队列长度
        for c in getattr(world, 'clouds', []):
            if getattr(world, '_fix_cloud_load_obs', False):
                cap = c.max_concurrency if c.max_concurrency > 0 else max(c.batch_size_limit, 1)
                total_load += len(c.batch_processing) + len(c.batch_buffer)
                total_capacity += cap
                continue
            q_len = sum(len(q) for q in c.priority_server.priority_queues.values())
            total_load += q_len
            total_capacity += 50.0
        return float(np.clip(total_load / max(total_capacity, 1.0), 0.0, 1.0))
