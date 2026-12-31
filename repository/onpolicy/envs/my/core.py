import math
from math import log
import numpy as np
try:
    from . import task_queue
    from .visualize import QueueVisualizer
except ImportError:
    import task_queue
    from visualize import QueueVisualizer

debug = False


def assign_dynamic_regions(agents, servers, cap=None):
    """H-DAS revision (R1-4): deterministic region assignment for the GRC.

    Region j is the set of IMRs whose nearest reachable, non-faulted edge server
    is server j (ties broken by server id).  An IMR with no reachable
    non-faulted server is assigned to the nearest non-faulted server by
    distance (so every IMR belongs to a region while any server is alive);
    only if all servers are faulted does it receive region id -1.

    Returns
        region_ids         [N] int64, zero-based server index or -1
        region_valid_mask  [N] float32, 1 if region_ids >= 0
        active_region_mask [M] float32, 1 if the region has >= 1 member
        region_slots       [M, cap] int64, member agent indices ordered by
                           (distance to the server, agent index); -1 = padding.
                           Members beyond ``cap`` are truncated deterministically.
    """
    num_agents = len(agents)
    num_regions = len(servers)
    if cap is None or cap <= 0:
        cap = max(num_agents, 1)
    region_ids = np.full(num_agents, -1, dtype=np.int64)
    region_dist = np.full(num_agents, np.inf, dtype=np.float64)
    server_by_id = {int(getattr(server, 'id', idx + 1)): (idx, server)
                    for idx, server in enumerate(servers)}

    for agent_idx, agent in enumerate(agents):
        reachable = set(int(sid) for sid in getattr(agent, 'server_list', []) if sid is not None)
        distances = getattr(agent.state, 'distance_to_server', None) or {}
        reach_cands, any_cands = [], []
        for server_id, (region_idx, server) in sorted(server_by_id.items()):
            if getattr(server, '_is_faulted', False):
                continue
            distance = distances.get(server_id, None)
            if distance is None:
                try:
                    distance = float(np.hypot(agent.state.p_pos[0] - server.state.p_pos[0],
                                              agent.state.p_pos[1] - server.state.p_pos[1]))
                except Exception:
                    distance = float('inf')
            distance = float(distance)
            if not np.isfinite(distance):
                distance = 1e12
            any_cands.append((distance, server_id, region_idx))
            if server_id in reachable:
                reach_cands.append((distance, server_id, region_idx))
        cands = reach_cands if reach_cands else any_cands
        if cands:
            d, _sid, region_idx = min(cands, key=lambda item: (item[0], item[1]))
            region_ids[agent_idx] = int(region_idx)
            region_dist[agent_idx] = d

    region_valid_mask = (region_ids >= 0).astype(np.float32)
    active_region_mask = np.zeros(num_regions, dtype=np.float32)
    region_slots = np.full((num_regions, cap), -1, dtype=np.int64)
    for j in range(num_regions):
        members = [i for i in range(num_agents) if region_ids[i] == j]
        members.sort(key=lambda i: (region_dist[i], i))
        members = members[:cap]
        if members:
            active_region_mask[j] = 1.0
            region_slots[j, :len(members)] = members
    return region_ids, region_valid_mask, active_region_mask, region_slots

class Task:
    def __init__(self, u_name, tsId, task_type=None):
        self._mRIndex = u_name
        self._timeIndex = tsId  # 任务到达时间
        self._state = 0  # 0 ：初始/新任务, 1 ：已提交到边缘，执行中, 2 ：完成本地计算, 3 ：任务失败
        
        self.input_data = 800  # 单位：KB
        self.exe_data = float(3e9)  # 单位：cycles
        self.delay_tol = 1.5
        # self.input_data = int(np.random.randint(400, 1000))  # 单位：KB
        # self.exe_data = float(np.random.uniform(1.6e9, 4e9))  # 单位：cycles
        # self.delay_tol = float(np.random.uniform(0.3, 2.0))
        
        if task_type is None:
            self.type = int(np.random.randint(0, 2))
        else:
            self.type = int(task_type)
        self.cost_total = 0.0
        self.offloading_target = None  # 标识任务卸载目标：'local' 或 'edge'
        self.utility_total = 0.0
        self.c_norm = 0.0

class EntityState(object):
    p_pos: list
    p_vel: list

    def __init__(self):
        self.p_pos = [0, 0, 0]  # physical position [0]:x [1]:y [2]:z
        self.p_vel = [0, 0, 0]  # physical velocity [0]:x [1]:y [2]:z

class AgentState(EntityState):

    def __init__(self):
        super(AgentState, self).__init__()
        self.energy_const = 25  # 能量约束，单位：
        self.task_i_s = None  # input size
        self.task_e_s = None  # execution size
        self.task_delay_tol = None  # task deadline constraint
        self.task_delay_tol = None  # task deadline constraint
        # Gaussian-Markov Mobility Model Parameters
        self.mu = 0.5  # memory factor
        self.p_vel_mean = [0, 0, 0] # mean velocity
        self.p_vel_std = [1, 1, 0] # velocity std dev
        self.gm_sigma = 1.0 # Gaussian noise scale
        self.power_gain = None  # 对每个BS的信道功率增益
        self.trans_rate = None  # 数据传输速率
        self.trans_pow = 0.2  # w
        self.snr = None
        self.anchor_ser = None
        self.energy_cur = None  # current energy
        self.time_cur = None  # 当前时隙任务的时延
        self.num_conn = None
        self.kl = 1.00e-27  # 本地能耗系数
        self.distance_to_server = None  # 距离每个server的距离
        self.offload_pass_t = None
        self.offload_prev_t = 0
        self.task_q_left = None  # unexecuted task size in queue
        self.vir_q = 0  # virtual queue size

        self.epi_energy = 0
        self.og = 0.0
        self.finish = False
        self.max_vel = 15.0  # Default max velocity

class ServerState(EntityState):
    def __init__(self):
        super(ServerState, self).__init__()
        self.num_conn = None
        self.num_offload = None
        self.ke = 1.00e-29  # 服务器能耗系数


class Action(object):
    offload: list

    def __init__(self):
        self.local = None
        self.offload = []  # offload action 0: local, 1-M:edge
        self.v_resource_alloc = 1  # 本地资源分配ui0
        self.b_resource_alloc = 1  # 服务器资源分配uij


class Entity(object):
    def __init__(self):
        self.name = ''  # name
        self.type = ''  # type
        self.id = 0
        self.size = 0.050  # properties in figure
        self.state = EntityState()  # state
        self.color = None  # color
        self.initial_mass = 1.0  # mass

    @property
    def mass(self):
        return self.initial_mass

class MecServer(Entity):
    con_agents: dict
    state: ServerState

    def __init__(self, freq=20.0e9):
        super(MecServer, self).__init__()
        # entity is not movable by default
        self.freq = freq  # frequency 服务器的最大计算资源
        self.bandwidth = 20e6  # bandwidth
        self.com_range = 400  # communication range
        self.n_propeller = 4  # number of propellers
        self.air_rho = 1.29  # air density
        self.wing_len = 0.20  # wing area in m
        self.energy_const = 25  # 能量约束
        self.weight = 0.8  # utility权重
        self.movable = False
        self.agent_dict = {}
        self.state = ServerState()
        self.priority_server = task_queue.PriorityQueueServer(self.id, self.freq)

    @property
    def connected_agents(self):
        return self.con_agents

    def submit_offload_task(self, agent: 'MecAgent', is_critical: bool = False):
        task_id = getattr(agent.task, 'submission_id', None) or f"{agent.id}-{agent.task._timeIndex}"
        comp_req = float(agent.state.task_e_s)
        slot_time = self.priority_server.slot_time
        delay_tol = float(agent.state.task_delay_tol)
        max_slots = int(np.ceil(delay_tol / slot_time)) if slot_time > 0 else int(1)
        t = task_queue.ComputeTask(
            task_id=task_id,
            agent_id=str(agent.id),
            computation_requirement=comp_req,
            max_tolerance_delay=max_slots,
            creation_slot=self.priority_server.current_slot,
            current_comp_resource=0.0,
            is_critical=is_critical,
            owner=getattr(agent.task, 'owner', None),
        )
        if t.owner is not None:
            agent._execution_ledger.attach(t, self.id)
        self.priority_server.add_task(t)

    def reset(self):
        self.agent_dict = {}
        self.priority_server.reset()


class CloudServer(MecServer):
    """云服务器：更高算力、全局可达、额外回程延迟、内置 Batch Scheduler"""
    def __init__(self, freq=30.0e9, cloud_latency=0.03, batch_size_limit=64, max_wait_slots=2):
        super(CloudServer, self).__init__(freq=freq)
        self.com_range = float('inf')  # 全局可达，无通信范围限制
        self.cloud_latency = cloud_latency  # 边缘到云的单程回程延迟（秒）
        self.type = 'cloud'
        self.movable = False

        # AMLAS-HD: Batch Scheduler Properties (§4.2.1)
        self.batch_buffer = []      # Tasks waiting for batch processing
        self.batch_processing = []  # Tasks currently executing in parallel
        self.batch_size_limit = batch_size_limit
        self.max_wait_slots = max_wait_slots     # Max wait time before forcing dispatch
        # Revision 20261024 opt-in realism (0 = legacy behaviour)
        self.max_concurrency = 0     # aggregate capacity K*freq shared when >K tasks active
        self.backhaul_mbps = 0.0     # shared FIFO edge->cloud link
        self._link_free_t = 0.0

    def load_index(self) -> float:
        """Smooth cloud congestion index in [0,1) (used with --fix_cloud_load_obs).

        x = n_compute / capacity + backhaul_backlog_s / 1 s;  index = 1 - exp(-x)
        n_compute  = tasks executing or uploaded-and-waiting (excludes tasks still uploading,
                     which are represented by the backlog term instead of being double counted)
        capacity   = max_concurrency K if K > 0 else batch_size_limit
        backlog    = seconds until the shared edge->cloud link is free (0 when backhaul model off)
        The exponential keeps the feature informative instead of saturating at 1.
        """
        cap = self.max_concurrency if self.max_concurrency > 0 else max(self.batch_size_limit, 1)
        slot = self.priority_server.current_slot
        n = len(self.batch_processing) + sum(1 for i in self.batch_buffer if i.get('ready_slot', -1) <= slot)
        backlog = 0.0
        if self.backhaul_mbps > 0:
            backlog = max(0.0, self._link_free_t - slot * self.priority_server.slot_time)
        return float(1.0 - np.exp(-(n / cap + backlog)))

    def upload_delay(self, upload_kb: float, now_t: float) -> float:
        """Projected finish delay of an upload of ``upload_kb`` started at ``now_t`` (no state change)."""
        if self.backhaul_mbps <= 0:
            return 0.0
        start = max(now_t, self._link_free_t)
        return start + float(upload_kb) * 8000.0 / (self.backhaul_mbps * 1e6) - now_t

    def submit_offload_task(self, agent: 'MecAgent', is_critical: bool = False, upload_kb: float = 0.0):
        """Override to use batch buffer instead of DPRAS priority queue"""
        task_id = getattr(agent.task, 'submission_id', None) or f"{agent.id}-{agent.task._timeIndex}-cloud"
        comp_req = float(agent.state.task_e_s)
        slot_time = self.priority_server.slot_time
        delay_tol = float(agent.state.task_delay_tol)
        max_slots = int(np.ceil(delay_tol / slot_time)) if slot_time > 0 else int(1)
        
        t = task_queue.ComputeTask(
            task_id=task_id,
            agent_id=str(agent.id),
            computation_requirement=comp_req,
            max_tolerance_delay=max_slots,
            creation_slot=self.priority_server.current_slot,
            current_comp_resource=1.0, 
            is_critical=is_critical,
            owner=getattr(agent.task, 'owner', None),
        )
        if t.owner is not None:
            agent._execution_ledger.attach(t, self.id)
        item = {'task': t, 'arrival_slot': self.priority_server.current_slot}
        if self.backhaul_mbps > 0:
            now_t = self.priority_server.current_slot * slot_time
            finish = now_t + self.upload_delay(upload_kb, now_t)
            self._link_free_t = finish
            item['ready_slot'] = int(np.ceil(finish / slot_time - 1e-9))
        self.batch_buffer.append(item)
        t.status = task_queue.TaskStatus.PENDING

    def process_time_slot_cloud(self):
        """AMLAS-HD: Batch processing logic"""
        self.priority_server.current_slot += 1
        self.priority_server.total_processing_slots += 1

        # 1. Dispatch batch from buffer
        dispatch_now = []
        keep_in_buffer = []
        uploading = [i for i in self.batch_buffer if i.get('ready_slot', -1) > self.priority_server.current_slot]
        if uploading:
            self.batch_buffer = [i for i in self.batch_buffer if i.get('ready_slot', -1) <= self.priority_server.current_slot]
        for item in self.batch_buffer:
            wait_time = self.priority_server.current_slot - item['arrival_slot']
            # Dispatch if wait time exceeds or if we can fill a batch
            if wait_time >= self.max_wait_slots:
                dispatch_now.append(item)
            else:
                keep_in_buffer.append(item)
                
        # Fill batch up to limit if there are enough tasks
        if len(self.batch_buffer) >= self.batch_size_limit:
            dispatch_now = self.batch_buffer[:self.batch_size_limit]
            keep_in_buffer = self.batch_buffer[self.batch_size_limit:]

        self.batch_buffer = keep_in_buffer + uploading
        self.batch_processing.extend([i['task'] for i in dispatch_now])
        for t in self.batch_processing:
            if t.status == task_queue.TaskStatus.PENDING:
                t.status = task_queue.TaskStatus.PROCESSING

        # 2. Parallel Execution (each task gets dedicated VM processing power = self.freq)
        completed = []
        slot_time = self.priority_server.slot_time
        share = 1.0
        if self.max_concurrency > 0 and len(self.batch_processing) > self.max_concurrency:
            share = self.max_concurrency / len(self.batch_processing)
        for t in list(self.batch_processing):
            time_elapsed = self.priority_server.current_slot - t.creation_slot
            if time_elapsed > t.max_tolerance_delay:
                t.status = task_queue.TaskStatus.FAILED
                t.failure_reason = "Cloud processing timeout"
                t.failure_slot = self.priority_server.current_slot
                self.priority_server.failed_tasks.append(t)
                self.batch_processing.remove(t)
                continue

            cur_comp = slot_time * self.freq * share
            t.processed_computation += min(cur_comp, t.remaining_computation)
            t.energy_total += 0.5  # placeholder cloud energy
            t.cost_total += self.priority_server.cost * self.freq * slot_time * 1e-9

            if cur_comp >= t.remaining_computation:
                t.remaining_computation = 0
                t.status = task_queue.TaskStatus.COMPLETED
                t.completion_slot = self.priority_server.current_slot
                # actual time spent
                t.time_total = time_elapsed * slot_time
                self.priority_server.completed_tasks.append(t)
                self.batch_processing.remove(t)
                completed.append(t)
            else:
                t.remaining_computation -= cur_comp

        return completed

    def reset(self):
        super().reset()
        self._link_free_t = 0.0
        self.batch_buffer.clear()
        self.batch_processing.clear()
        # completed/failed already cleared by PriorityQueueServer.reset via super


class MecAgent(Entity):
    state: AgentState

    def __init__(self):
        super(MecAgent, self).__init__()
        self.movable = True  # agents are movable by default
        self.u_range = None  # communication range
        self.time = 0  # initial simulation time
        self.energy_avg = .5  # average energy consumption
        self.freq = 2.4e9  # UE frequency
        self.state = AgentState()  # state
        self.action = Action()  # action
        self.action_callback = None
        self.server_list = []
        self.avail_action = []
        self.task = Task(self.name, 0)
        self.pending_offload_task_id = None  # "{agent.id}-{agent.task._timeIndex}"
        self.pending_server_id = None
        self.cur_server_id = None
        self.utility_history = []
        self.last_utility = None
        self.agent_cost_max = 2000

        self.ag_utility = 0.0
        self.ser_utility = 0.0

class MecWorld(object):
    num_users: int
    agents: list[MecAgent]
    servers: list[MecServer]

    def __init__(self):
        self.world_id = None
        self.x_range = 1000  # x range in meters
        self.y_range = 1000  # y range in meters
        self.z_range = 200  # z range in meters

        self.collaborative = False

        # list of agents and entities (can change at execution-time!)
        self.agents = []  # 智能体列表
        self.servers = []  # MEC边缘服务器列表
        self.clouds = []   # 云服务器列表
        self.num_users = 0
        self.num_servers = 0
        self.num_clouds = 0

        # offload dimensionality
        self.dim_offload = None
        self.dim_power = 1
        self.bandwidth = None  # bandwidth

        # channel state dimensionality
        self.dim_c = 1  # 信道状态维度
        # position dimensionality
        self.dim_p = 3  # 位置的维度，3维
        # task size dimensionality
        self.dim_task_size = 1  # 任务量维度
        self.dim_task_type = 1  # task type dimensionality
        # simulation timestep
        self.slot_time = 2  # 模拟的时间步长
        self.time = 0  # simulation time
        self.time = 0  # simulation time
        self.max_time = 1000  # maximum time for one episode
        self.task_input_size = 800 # Default task input size

        # memorability parameter
        self.m = 0.5  # 记忆性参数μ
        self.kappa = 1.00e-28  # 电容常数
        self.local_c = 500  # 本地cpu时钟频率
        self.energy_u_b = 0.001  # in J
        self.p_max = 1  # maximum power, in W
        self.p_min = 0.001  # minimum power, in W
        self.x_local = 5000  # local computing speed
        self.x_edge = 5000  # edge computing speed
        self.max_energy = None
        self.avg_energy = None
        self.trade_lambda = None

        self.noise_in_DBm = -114  # background noise power constant, -114 in dBm
        self.b_noise = 10 ** (self.noise_in_DBm / 10)  # 5.011872336272715e-12 in mW
        self.b_noise_InW = self.b_noise / 1000

        self._MAX_LOCAL_FREQUENCY = 1.5e9  # 本地cpu最大频率, 1.5GHz

        self.local_count = 0  # 本地计数
        self.edge_count = 0  # 边缘计数
        self.ly_coe = 100  # lyapunov coefficient
        self.context_delay_number = 5e-11  # 计算上下文传输延迟的常数

        self.debug = True  # 调试信息
        self.visualizer = QueueVisualizer()
        self.sat_weight = 0.8  # 机器人效用的w参数
        self.server_util_a = 1.0
        self.server_util_b = 1.0
        self.server_util_c = 0.1
        self.server_util_d = 0.1
        self._last_server_status = {}
        self._cache_og_total = None
        self._cache_server_utils = None
        self._cache_agent_utils = None
        self.fail_penalty = 1.0

        self.server_cost_max = 50.0  # 服务器最大资源单价
        
        self.step_success_count = 0
        self.step_fail_count = 0

        # --- AMLAS-HD: DAG Workflow Management ---
        self.workflow_manager = None
        self._use_dag = False
        self._use_dag_mask = False
        self._dag_mask_mode = 'hard'
        self._use_soft_dag_mask = False
        self._dag_mask_deadline_gate = False
        self._use_load_mask = False
        self._cloud_requires_edge_uplink = False
        self._use_reward_shaping = False
        self._dag_ratio = 0.3
        self._dag_generator = None
        self._use_workflow_trace = False
        self._workflow_trace = None
        self._assign_rng = None
        self._task_type_rng = None
        self._mobility_rng = None
        self._channel_rng = None
        self._init_pos_rng = None
        self._assignment_log = None
        self._exo_log = None
        self._exo_log_enabled = False
        self._decision_log = None  # per-subtask placement decisions (no idle-agent overcount)
        self._decision_seen = None
        self._current_agent_subtasks = {}
        self.dag_task_ewma = {}  # AMLAS-HD: EWMA executor estimates by task_id

    # return all entities in the world
    # 获取包含所有智能体对象的列表
    @property
    def agents_list(self):
        return self.agents

    @property
    def servers_list(self):
        return self.servers

    @property
    def max_local_frequency(self):
        return self._MAX_LOCAL_FREQUENCY

    # ========= Edge Fault Injection (§5.3.5(4)) =========

    def inject_server_fault(self, server_idx: int):
        """模拟边缘服务器宕机：通信范围归零，队列中任务全部标记失败"""
        server = self.servers[server_idx]
        server.com_range = 0  # 不再接受新连接
        server._is_faulted = True

        # 将所有正在排队的任务标记为失败
        for priority_level, q in server.priority_server.priority_queues.items():
            for item in list(q):
                t = item['task']
                t.status = task_queue.TaskStatus.FAILED
                t.failure_reason = "Server fault"
                t.failure_slot = server.priority_server.current_slot
                server.priority_server.failed_tasks.append(t)
            q.clear()

        # 清空正在处理的任务
        if hasattr(server.priority_server, 'currently_processing'):
            for t in server.priority_server.currently_processing:
                t.status = task_queue.TaskStatus.FAILED
                t.failure_reason = "Server fault"
                server.priority_server.failed_tasks.append(t)
            server.priority_server.currently_processing = []

        print(f"[FAULT] Server {server.name} (idx={server_idx}) faulted at time={self.time}")

    # update state of the world
    def step(self):
        self.time += 1

        # --- Edge Fault Injection Schedule ---
        if hasattr(self, '_fault_schedule') and self._fault_schedule:
            if self.time in self._fault_schedule:
                for sid in self._fault_schedule[self.time]:
                    self.inject_server_fault(sid)

        # update agent state
        self._ended_agents_ids_step = []

        # --- AMLAS-HD: DAG workflow arrival ---
        if self._use_dag and self.workflow_manager is not None and self._dag_generator is not None:
            if not (getattr(self, '_assign_before_decision', False) and getattr(self, '_preassigned_for', None) == self.time):
                self._generate_dag_workflows()
                self._assign_dag_tasks()

        self.update_conn_state()
        # P1: clear per-step placement-decision flags BEFORE action-state may set them.
        # (Previously cleared after update_agent_action_state, wiping the mask source.)
        for agent in self.agents:
            agent._p1_placement_decision = False
        for agent in self.agents:
            self.update_agent_position_state(agent)
            self.update_agent_channel_state(agent)
            self.update_agent_task_state(agent)
            self.update_agent_action_state(agent)

        # Paired acceptance: exogenous state summary (positions/channels/faults only)
        if getattr(self, "_exo_log_enabled", False) and getattr(self, "_exo_log", None) is not None:
            try:
                from .workflow_trace import snapshot_exo_state
                self._exo_log.append(snapshot_exo_state(self))
            except Exception:
                pass

        # agent按照边缘/本地/云的策略完成处理
        for agent in self.agents:
            if hasattr(self, 'execution') and agent.task._state in (2, 3):
                continue  # sibling cancellation may have happened earlier in this slot
            # P0.2: single placement is non-preemptive — once submitted, wait for
            # poll/consume; do not re-enter local/edge/cloud_cost with a new action.
            if hasattr(self, 'execution') and self.execution.is_inflight(agent):
                continue
            if agent.action.local == 1:
                self.local_cost(agent)
            elif hasattr(agent, '_offload_to_cloud') and agent._offload_to_cloud:
                self.cloud_cost(agent)
            else:
                self.edge_cost(agent)

        # 记录每台服务器（边缘+云）在 process_time_slot 前的状态
        pre_stats = {}
        for s in self.servers:
            pre_stats[s.id] = {
                'completed': len(s.priority_server.completed_tasks),
                'failed': len(s.priority_server.failed_tasks)
            }
        for c in self.clouds:
            pre_stats[c.id] = {
                'completed': len(c.priority_server.completed_tasks),
                'failed': len(c.priority_server.failed_tasks)
            }

        # 记录各边缘服务器准备处理前的队列负载（用于衡量ELBI）
        loads = []
        for s in self.servers:
            total_q = sum(len(q) for q in s.priority_server.priority_queues.values())
            loads.append(total_q)
        if len(loads) < 2:
            self._current_elbi = 0.0
        else:
            self._current_elbi = float(np.std(loads))

        # 服务器处理任务（边缘+云）
        for s in self.servers:
            s.priority_server.process_time_slot()
        for c in self.clouds:
            c.process_time_slot_cloud()

        # 计算本 step 新增的成功/失败任务数
        self.step_success_count = 0
        self.step_fail_count = 0
        all_compute_nodes = list(self.servers) + list(self.clouds)
        for s in all_compute_nodes:
            self.step_success_count += len(s.priority_server.completed_tasks) - pre_stats[s.id]['completed']
            self.step_fail_count += len(s.priority_server.failed_tasks) - pre_stats[s.id]['failed']

        # 检查任务结果（边缘+云）
        if hasattr(self, 'execution'):
            self.execution.poll()
        for agent in ([] if hasattr(self, 'execution') else self.agents):
            if agent.pending_offload_task_id and agent.pending_server_id:
                # 找到对应的计算节点
                target_node = None
                if hasattr(agent, '_offload_to_cloud') and agent._offload_to_cloud:
                    cloud_idx = getattr(agent, '_cloud_idx', 0)
                    if cloud_idx < len(self.clouds):
                        target_node = self.clouds[cloud_idx]
                else:
                    sid = agent.pending_server_id
                    if 1 <= sid <= len(self.servers):
                        target_node = self.servers[sid - 1]
                
                if target_node is None:
                    continue
                
                done = False
                for t in target_node.priority_server.completed_tasks:
                    if t.task_id == agent.pending_offload_task_id:
                        agent.task._state = 2
                        trans_t = float(agent.state.time_cur) if agent.state.time_cur is not None else 0.0
                        agent.state.time_cur = trans_t + t.time_total
                        # 计算上下文转移延迟（仅适用于边缘）
                        if not (hasattr(agent, '_offload_to_cloud') and agent._offload_to_cloud):
                            prev_sid = int(agent.state.offload_prev_t) if agent.state.offload_prev_t else 0
                            cur_sid = int(np.argmax(agent.action.offload) + 1)
                            if prev_sid != 0 and cur_sid != prev_sid:
                                agent.state.time_cur = float(agent.state.time_cur) + (float(agent.task.exe_data) * float(self.context_delay_number))

                        agent.state.energy_cur += t.energy_total
                        agent.state.epi_energy = agent.state.energy_cur
                        agent.task.cost_total = t.cost_total
                        self._ended_agents_ids_step.append(agent.id)
                        try:
                            self.update_workflow_state(agent, task_finished=True)
                        except Exception:
                            pass
                        done = True
                        break

                if not done:
                    for t in target_node.priority_server.failed_tasks:
                        if t.task_id == agent.pending_offload_task_id:
                            agent.task._state = 3
                            max_slots = int(t.max_tolerance_delay)
                            agent.state.time_cur = max_slots * float(target_node.priority_server.slot_time)
                            self._ended_agents_ids_step.append(agent.id)
                            try:
                                self.update_workflow_state(agent, task_failed=True)
                            except Exception:
                                pass
                            done = True
                            break

        for agent in self.agents:
            u = self.agent_utility(agent)
            if hasattr(agent, '_offload_to_cloud') and agent._offload_to_cloud:
                mode = 'cloud'
            elif sum(agent.action.offload) > 0:
                mode = 'edge'
            else:
                mode = 'local'
            entry = {
                'slot': self.time,
                'utility': u,
                'completed': bool(agent.task and agent.task._state == 2),
                'failed': bool(agent.task and agent.task._state == 3),
                'mode': mode,
                'server_id': (int(np.argmax(agent.action.offload) + 1) if sum(agent.action.offload) > 0 else None)
            }
            agent.utility_history.append(entry)
            agent.last_utility = u

        # Revision 20261024 (--assign_before_decision): run next slot's arrival + assignment now
        # (same ordering relative to all RNG consumers) so the next observation shows the subtask
        # the next action will place.
        if getattr(self, '_assign_before_decision', False) and self._use_dag \
                and self.workflow_manager is not None and self._dag_generator is not None:
            self.time += 1
            try:
                self._generate_dag_workflows()
                self._assign_dag_tasks()
            finally:
                self.time -= 1
            self._preassigned_for = self.time + 1
            for a in self.agents:
                if a.id in self._current_agent_subtasks and a.task is not None:
                    a.state.task_i_s = a.task.input_data
                    a.state.task_e_s = a.task.exe_data
                    a.state.task_delay_tol = float(a.task.delay_tol)
        
    # update position state for a particular agent
    def update_agent_position_state(self, agent: MecAgent):
        """
        update position using Gauss-Markov Mobility Model
        v_i(t+1) = mu * v_i(t) + (1-mu) * v_mean + sqrt(1-mu^2) * sigma * N(0,1)
        l_i(t+1) = l_i(t) + v_i(t) * tau
        """
        s = agent.state
        
        # 1. Update Velocity
        _mob_rng = getattr(self, "_mobility_rng", None)
        if _mob_rng is not None:
            noise = _mob_rng.normal(0, 1, 3)  # N(0,1) via dedicated stream under trace
        else:
            noise = np.random.normal(0, 1, 3) # N(0,1)
        noise[2] = 0 # z-axis noise is 0
        
        mu = s.mu
        sigma = s.gm_sigma
        
        # Calculate new velocity
        for i in range(2): # only update x and y
            # GM formula: v = mu*v + (1-mu)*mean + sqrt(1-mu^2)*sigma*noise
            s.p_vel[i] = mu * s.p_vel[i] + \
                         (1 - mu) * s.p_vel_mean[i] + \
                         np.sqrt(1 - mu**2) * sigma * noise[i]
        
        # Cap velocity to reasonable limits (optional but good for stability)
        max_vel = s.max_vel # m/s
        current_speed = np.sqrt(s.p_vel[0]**2 + s.p_vel[1]**2)
        if current_speed > max_vel:
             scale = max_vel / current_speed
             s.p_vel[0] *= scale
             s.p_vel[1] *= scale

        # 2. Update Position
        s.p_pos[0] += s.p_vel[0] * self.slot_time
        s.p_pos[1] += s.p_vel[1] * self.slot_time
        
        # 3. Boundary Handling (Reflection)
        # x-axis
        if s.p_pos[0] < 0:
            s.p_pos[0] = -s.p_pos[0]
            s.p_vel[0] = -s.p_vel[0] # Reflect velocity
            s.p_vel_mean[0] = -s.p_vel_mean[0] # Reflect mean direction
        elif s.p_pos[0] > self.x_range:
            s.p_pos[0] = 2 * self.x_range - s.p_pos[0]
            s.p_vel[0] = -s.p_vel[0]
            s.p_vel_mean[0] = -s.p_vel_mean[0]

        # y-axis
        if s.p_pos[1] < 0:
            s.p_pos[1] = -s.p_pos[1]
            s.p_vel[1] = -s.p_vel[1]
            s.p_vel_mean[1] = -s.p_vel_mean[1]
        elif s.p_pos[1] > self.y_range:
            s.p_pos[1] = 2 * self.y_range - s.p_pos[1]
            s.p_vel[1] = -s.p_vel[1]
            s.p_vel_mean[1] = -s.p_vel_mean[1]
            
        # Ensure z is 0 (2D plane)
        s.p_pos[2] = 0

    def _selected_action_index(self, agent: MecAgent) -> int:
        """Return action index from the current one-hot action: 0=local, 1..M=edge, M+1..=cloud."""
        if getattr(agent.action, 'local', 0) == 1:
            return 0
        if sum(agent.action.offload) > 0:
            return int(np.argmax(agent.action.offload)) + 1
        return 0

    def _set_agent_action_index(self, agent: MecAgent, action_idx: int) -> None:
        total_actions = len(self.servers) + len(self.clouds) + 1
        action_idx = int(max(0, min(action_idx, total_actions - 1)))
        agent.action.local = 1 if action_idx == 0 else 0
        agent.action.offload = np.zeros(total_actions - 1, dtype=float)
        if action_idx > 0:
            agent.action.offload[action_idx - 1] = 1.0

    def _edge_queue_wait_time(self, server: MecServer) -> float:
        queued_work = 0.0
        for queue in server.priority_server.priority_queues.values():
            for item in queue:
                task = item.get('task') if isinstance(item, dict) else item
                queued_work += float(getattr(task, 'remaining_computation', 0.0) or 0.0)
        power = float(getattr(server.priority_server, 'total_computation_power', server.freq))
        return queued_work / max(power, 1e-9)

    def _cloud_upload_kb(self, agent: MecAgent, cloud: CloudServer) -> float:
        """KB crossing the edge-cloud link: subtask input + dependency data not already on the cloud."""
        kb = float(getattr(agent.task, 'input_data', 0.0) or 0.0)
        if self._use_dag and agent.id in self._current_agent_subtasks:
            subtask, workflow = self._current_agent_subtasks[agent.id]
            if subtask is not None and workflow is not None:
                for pid in subtask.predecessors:
                    pred = workflow.tasks[pid]
                    if pred.placement != cloud.id:
                        kb += float(pred.output_size)
        return kb

    def _cloud_queue_wait_time(self, cloud: CloudServer) -> float:
        queued_work = 0.0
        for item in getattr(cloud, 'batch_buffer', []):
            task = item.get('task') if isinstance(item, dict) else item
            queued_work += float(getattr(task, 'remaining_computation', 0.0) or 0.0)
        for task in getattr(cloud, 'batch_processing', []):
            queued_work += float(getattr(task, 'remaining_computation', 0.0) or 0.0)
        power = float(getattr(cloud, 'freq', getattr(cloud.priority_server, 'total_computation_power', 1.0)))
        return queued_work / max(power, 1e-9)

    def _edge_transmission_time(self, agent: MecAgent, server_id: int) -> float:
        gain = None if agent.state.power_gain is None else agent.state.power_gain.get(server_id)
        if gain is None or not np.isfinite(gain) or gain <= 0:
            return float('inf')
        trans_rate = self.bandwidth * log(
            1 + (agent.action.v_resource_alloc * agent.state.trans_pow * gain / self.b_noise_InW), 2
        )
        if not np.isfinite(trans_rate) or trans_rate <= 0:
            return float('inf')
        return float(agent.state.task_i_s) * 8000.0 / trans_rate

    def _nearest_reachable_edge_id(self, agent: MecAgent):
        best_sid = None
        best_dist = float('inf')
        for sid in getattr(agent, 'server_list', []):
            if sid < 1 or sid > len(self.servers):
                continue
            server = self.servers[sid - 1]
            if getattr(server, '_is_faulted', False):
                continue
            dist = agent.state.distance_to_server.get(sid, float('inf')) if agent.state.distance_to_server else float('inf')
            if dist < best_dist:
                best_dist = dist
                best_sid = sid
        return best_sid

    def _nearest_alive_edge_id(self, agent: MecAgent):
        """Nearest non-faulted edge (1-based id) regardless of coverage; used only to
        evaluate the communication cost of cloud execution (Sec. IV-C)."""
        best_sid, best_dist = None, float('inf')
        dists = agent.state.distance_to_server or {}
        for idx, server in enumerate(self.servers):
            if getattr(server, '_is_faulted', False):
                continue
            sid = int(getattr(server, 'id', idx + 1))
            dist = float(dists.get(sid, float('inf')))
            if dist < best_dist:
                best_dist, best_sid = dist, sid
        return best_sid

    def _is_action_available(self, agent: MecAgent, action_idx: int) -> bool:
        total_actions = len(self.servers) + len(self.clouds) + 1
        if action_idx < 0 or action_idx >= total_actions:
            return False
        avail = getattr(agent, 'avail_action', None)
        if avail is not None and len(avail) > action_idx and avail[action_idx] == 0:
            return False
        if action_idx == 0:
            return True
        if action_idx <= len(self.servers):
            server = self.servers[action_idx - 1]
            return (not getattr(server, '_is_faulted', False)) and action_idx in getattr(agent, 'server_list', [])
        cloud_idx = action_idx - len(self.servers) - 1
        if cloud_idx < 0 or cloud_idx >= len(self.clouds):
            return False
        cloud = self.clouds[cloud_idx]
        if getattr(cloud, '_is_faulted', False):
            return False
        # Manuscript Sec. IV-C: cloud admissibility is independent of current edge
        # reachability unless --cloud_requires_edge_uplink is set (R1-2).
        if getattr(self, '_cloud_requires_edge_uplink', False):
            return self._nearest_reachable_edge_id(agent) is not None
        return True

    def _action_deadline(self, agent: MecAgent) -> float:
        if self._use_dag and agent.id in self._current_agent_subtasks:
            _subtask, workflow = self._current_agent_subtasks[agent.id]
            if workflow is not None and getattr(workflow, 'deadline', None) is not None:
                return float(workflow.deadline)
        if agent.state.task_delay_tol is not None:
            return float(agent.state.task_delay_tol)
        if agent.task is not None and getattr(agent.task, 'delay_tol', None) is not None:
            return float(agent.task.delay_tol)
        return float('inf')

    def _projected_completion_time(self, agent: MecAgent, action_idx: int) -> float:
        task_work = float(agent.state.task_e_s if agent.state.task_e_s is not None else getattr(agent.task, 'exe_data', 0.0))
        if action_idx == 0:
            return task_work / max(agent.action.v_resource_alloc * agent.freq, 1e-9)
        if action_idx <= len(self.servers):
            server = self.servers[action_idx - 1]
            trans_t = self._edge_transmission_time(agent, action_idx)
            wait_t = self._edge_queue_wait_time(server)
            exec_t = task_work / max(float(getattr(server, 'freq', 0.0)), 1e-9)
            return trans_t + wait_t + exec_t
        cloud_idx = action_idx - len(self.servers) - 1
        cloud = self.clouds[cloud_idx]
        nearest_sid = self._nearest_reachable_edge_id(agent)
        if nearest_sid is None:
            nearest_sid = self._nearest_alive_edge_id(agent)
        if nearest_sid is None:
            return float('inf')
        trans_t = self._edge_transmission_time(agent, nearest_sid)
        backhaul_t = 2.0 * float(getattr(cloud, 'cloud_latency', 0.0))
        wait_t = self._cloud_queue_wait_time(cloud)
        exec_t = task_work / max(float(getattr(cloud, 'freq', 0.0)), 1e-9)
        if getattr(cloud, 'max_concurrency', 0) > 0 or getattr(cloud, 'backhaul_mbps', 0) > 0:
            # realism mode: shared capacity + serialized upload replace the legacy estimate
            n = len(cloud.batch_processing) + len(cloud.batch_buffer) + 1
            k = cloud.max_concurrency
            share = 1.0 if k <= 0 or n <= k else k / n
            exec_t = task_work / max(float(cloud.freq) * share, 1e-9)
            now_t = cloud.priority_server.current_slot * cloud.priority_server.slot_time
            wait_t = cloud.upload_delay(self._cloud_upload_kb(agent, cloud), now_t)
        return trans_t + backhaul_t + wait_t + exec_t

    def _least_violating_fallback_action(self, agent: MecAgent) -> int:
        deadline = self._action_deadline(agent)
        candidates = []
        total_actions = len(self.servers) + len(self.clouds) + 1
        for action_idx in range(total_actions):
            if not self._is_action_available(agent, action_idx):
                continue
            completion_t = self._projected_completion_time(agent, action_idx)
            if not np.isfinite(completion_t):
                continue
            violation = max(0.0, completion_t - deadline)
            candidates.append((violation, completion_t, action_idx))
        if not candidates:
            # Explicit safety fallback: if all remote nodes are masked, offline, or unreachable,
            # execute locally to avoid sending work to an invalid node. This may violate the deadline.
            return 0
        candidates.sort(key=lambda item: (item[0], item[1], item[2]))
        return int(candidates[0][2])

    def update_agent_action_state(self, agent: MecAgent):
        """
        Decode the selected execution target (0=local, 1..M=edge, M+1..=cloud).
        H-DAS revision: if the selected target is not admissible (masked,
        unreachable or faulted), repair it with a deterministic least-violating
        fallback; local execution is always admissible.
        """
        original_action = self._selected_action_index(agent)
        if not self._is_action_available(agent, original_action):
            repaired_action = self._least_violating_fallback_action(agent)
            self._set_agent_action_index(agent, repaired_action)
            agent.last_fallback_action = {
                'from': int(original_action),
                'to': int(repaired_action),
                'reason': 'invalid_or_masked_action',
            }
        else:
            agent.last_fallback_action = None

        agent._offload_to_cloud = False
        agent._cloud_idx = 0
        if sum(agent.action.offload) > 0:
            offload_idx = int(np.argmax(agent.action.offload))  # 0-based index in offload array
            server_id = offload_idx + 1  # 1-based server id
            if server_id > self.num_servers:
                agent._offload_to_cloud = True
                agent._cloud_idx = server_id - self.num_servers - 1
                agent.cur_server_id = server_id
            else:
                agent.cur_server_id = server_id

        # P1: mark first placement of (workflow, subtask) for actor decision_mask.
        # Must NOT be gated on _decision_log (training normally leaves it None).
        # Optional decision log shares the same once-per-key set.
        if agent.id in getattr(self, "_current_agent_subtasks", {}):
            st, wf = self._current_agent_subtasks[agent.id]
            key = (str(getattr(wf, "workflow_id", "")), str(getattr(st, "task_id", "")))
            seen = getattr(self, "_decision_seen", None)
            if seen is None:
                self._decision_seen = set()
                seen = self._decision_seen
            if key not in seen:
                seen.add(key)
                agent._p1_placement_decision = True  # first placement of this (wf, subtask)
                dlog = getattr(self, "_decision_log", None)
                if dlog is not None:
                    final_idx = self._selected_action_index(agent)
                    if agent._offload_to_cloud:
                        exec_device = "cloud"
                    elif getattr(agent.action, "local", 0) == 1:
                        exec_device = "local"
                    else:
                        exec_device = "edge"
                    fb = getattr(agent, "last_fallback_action", None)
                    # Cloud availability at this pending-subtask decision (logging-only).
                    n_srv = len(self.servers)
                    n_cld = len(self.clouds)
                    cloud_i0 = n_srv + 1  # first cloud action index
                    phys = getattr(agent, "_avail_before_dag", None)
                    final_mask = getattr(agent, "avail_action", None)
                    cloud_phys_ok = None
                    cloud_selectable = None
                    cloud_dag_excluded = None
                    if n_cld > 0 and phys is not None and len(phys) > cloud_i0:
                        cloud_phys_ok = bool(float(phys[cloud_i0]) > 0.0)
                    if n_cld > 0 and final_mask is not None and len(final_mask) > cloud_i0:
                        cloud_selectable = bool(float(final_mask[cloud_i0]) > 0.0)
                    if cloud_phys_ok is not None and cloud_selectable is not None:
                        cloud_dag_excluded = bool(cloud_phys_ok and (not cloud_selectable))
                    dlog.append({
                        "slot": int(self.time),
                        "agent_id": int(agent.id),
                        "workflow_id": key[0],
                        "subtask_id": key[1],
                        "proposed": int(original_action),
                        "post_repair": int(final_idx),
                        "repaired": None if fb is None else dict(fb),
                        "exec_device": exec_device,
                        "cloud_phys_ok": cloud_phys_ok,
                        "cloud_dag_excluded": cloud_dag_excluded,
                        "cloud_selectable": cloud_selectable,
                        "n_servers": int(n_srv),
                        "n_clouds": int(n_cld),
                        "has_pending_subtask": True,
                    })

    def update_agent_channel_state(self, agent: MecAgent):
        """
        distance between two points
        agent 对每个 server 的信道功率增益保存在 agent.state.power_gain
        """
        channel_state = {}
        distance = {}
        for s in self.servers_list:
            xd = s.state.p_pos[0] - agent.state.p_pos[0]
            yd = s.state.p_pos[1] - agent.state.p_pos[1]
            zd = s.state.p_pos[2] - agent.state.p_pos[2]
            d = pow(xd ** 2 + yd ** 2 + zd ** 2, 1 / 2)
            if d <= 0.0:
                d = 1e-3
            d = max(d, 0.1)
            distance[s.id] = d
            # 信道状态
            path_loss = float(128 + 37.6 * log(max(d / 1000.0, 1e-6), 10))
            power_gain_coe = (10 ** (path_loss / 10)) ** -1
            _ch_rng = getattr(self, "_channel_rng", None)
            if _ch_rng is not None:
                rayleigh_coe = float(_ch_rng.rayleigh(scale=1, size=1)[0])
            else:
                rayleigh_coe = np.random.rayleigh(scale=1, size=1)[0]
            power_gain = power_gain_coe * rayleigh_coe
            if not np.isfinite(power_gain):
                power_gain = 1e-6
            power_gain = float(np.clip(power_gain, 1e-12, 1e6))
            channel_state[s.id] = power_gain
        agent.state.power_gain = channel_state
        agent.state.distance_to_server = distance

    def update_agent_task_state(self, agent: MecAgent):
        if hasattr(self, 'execution'):
            self.execution.prepare(agent)
            return
        if agent.task is None or agent.task._state in (2, 3):
            agent.task = Task(agent.name, self.time, task_type=self._sample_task_type())
            if hasattr(self, 'task_input_size'):
                agent.task.input_data = self.task_input_size
            agent.pending_offload_task_id = None
            agent.pending_server_id = None
        t = agent.task
        agent.state.task_i_s = t.input_data
        agent.state.task_e_s = t.exe_data
        agent.state.task_delay_tol = float(t.delay_tol)
        agent.state.task_type = t.type
        agent.state.task_q_left = 0

    def local_cost(self, agent: MecAgent):
        if agent.task is None:
            self.update_agent_task_state(agent)
        if hasattr(self, 'execution'):
            self.execution.begin(agent, 0)
        agent.task.offloading_target = 'local'

        agent.state.offload_pass_t = 0
        task = agent.task
        t_cost = task.exe_data / (agent.action.v_resource_alloc * agent.freq)
        e_cost = agent.state.kl * task.exe_data * pow((agent.action.v_resource_alloc * agent.freq), 2)
        agent.state.time_cur = t_cost
        agent.state.energy_cur = e_cost
        agent.state.epi_energy = e_cost

        if hasattr(self, 'execution'):
            self.execution.finish_local(agent, agent.state.time_cur > agent.task.delay_tol)
        elif agent.state.time_cur > agent.task.delay_tol:
            agent.task._state = 3
            try:
                self.update_workflow_state(agent, task_failed=True)
            except Exception:
                pass
        else:
            agent.task._state = 2
            try:
                self.update_workflow_state(agent, task_finished=True)
            except Exception:
                pass

        self._ended_agents_ids_step.append(agent.id)

        return t_cost, e_cost

    def edge_cost(self, agent: MecAgent):
        if agent.task is None:
            self.update_agent_task_state(agent)
        task = agent.task
        task.offloading_target = 'edge'
        offload_s_id = agent.cur_server_id  # 基站id：1234, 卸载下标为0123

        agent.state.offload_prev_t = agent.state.offload_pass_t if agent.state.offload_pass_t is not None else 0
        agent.state.offload_pass_t = offload_s_id
        server: MecServer = self.servers[offload_s_id - 1]

        ratio = self.bandwidth

        def compute_trans_rate():
            trans_rate = ratio * log((1 + (agent.action.v_resource_alloc * agent.state.trans_pow * agent.state.power_gain[offload_s_id] / self.b_noise_InW)), 2)
            return trans_rate

        agent.state.trans_rate = compute_trans_rate()
        trans_t = task.input_data * 8000 / agent.state.trans_rate if agent.state.trans_rate and agent.state.trans_rate > 0 else float('inf')
        trans_e = agent.action.v_resource_alloc * agent.state.trans_pow * trans_t
        cur_task_id = (self.execution.begin(agent, offload_s_id) if hasattr(self, 'execution')
                       else f"{agent.id}-{agent.task._timeIndex}")
        if agent.pending_offload_task_id != cur_task_id:
            is_crit = False
            if self._use_dag and agent.id in self._current_agent_subtasks:
                subtask, _ = self._current_agent_subtasks[agent.id]
                is_crit = getattr(subtask, 'is_critical', False) if subtask else False
                
            server.submit_offload_task(agent, is_critical=is_crit)
            agent.pending_offload_task_id = cur_task_id
            agent.pending_server_id = offload_s_id
            agent.task._state = 1
            t_cost = trans_t
            e_cost = trans_e
            agent.state.time_cur = t_cost
            agent.state.energy_cur = e_cost
            agent.last_comm_time = t_cost
            if hasattr(self, 'execution'):
                self.execution.records[cur_task_id]['communication_time'] = t_cost
            return

    def cloud_cost(self, agent: MecAgent):
        """云卸载成本计算：无线上行 + 回程延迟 + 云计算 + 回程延迟"""
        if agent.task is None:
            self.update_agent_task_state(agent)
        task = agent.task
        task.offloading_target = 'cloud'
        cloud_idx = getattr(agent, '_cloud_idx', 0)
        cloud: CloudServer = self.clouds[cloud_idx]

        # 找最近的边缘服务器作为中继
        nearest_sid = None
        min_dist = float('inf')
        for s in self.servers:
            d = agent.state.distance_to_server.get(s.id, float('inf')) if agent.state.distance_to_server else float('inf')
            if d < min_dist:
                min_dist = d
                nearest_sid = s.id
        if getattr(self, '_cloud_requires_edge_uplink', False):
            reach = self._nearest_reachable_edge_id(agent)
            if reach is not None:
                nearest_sid = reach

        # 1. 无线上行传输（终端→最近边缘）
        if nearest_sid is not None and nearest_sid in agent.state.power_gain:
            ratio = self.bandwidth
            trans_rate = ratio * log(
                (1 + (agent.action.v_resource_alloc * agent.state.trans_pow *
                      agent.state.power_gain[nearest_sid] / self.b_noise_InW)), 2)
        else:
            trans_rate = 1e6  # fallback

        trans_t = task.input_data * 8000 / trans_rate if trans_rate > 0 else float('inf')
        trans_e = agent.action.v_resource_alloc * agent.state.trans_pow * trans_t

        # 2. 回程延迟（边缘→云，往返）
        backhaul_delay = 2 * cloud.cloud_latency

        # 3. 提交到云服务器队列
        cur_task_id = (self.execution.begin(agent, cloud.id) if hasattr(self, 'execution')
                       else f"{agent.id}-{agent.task._timeIndex}-cloud")
        if agent.pending_offload_task_id != cur_task_id:
            is_crit = False
            if self._use_dag and agent.id in self._current_agent_subtasks:
                subtask, _ = self._current_agent_subtasks[agent.id]
                is_crit = getattr(subtask, 'is_critical', False) if subtask else False
                
            cloud.submit_offload_task(agent, is_critical=is_crit,
                                      upload_kb=self._cloud_upload_kb(agent, cloud))
            agent._cloud_submitted_step = self.time
            agent.pending_offload_task_id = cur_task_id
            agent.pending_server_id = cloud.id
            agent.task._state = 1
            agent.state.time_cur = trans_t + backhaul_delay
            agent.state.energy_cur = trans_e
            agent.state.trans_rate = trans_rate
            agent.last_comm_time = trans_t + backhaul_delay
            if hasattr(self, 'execution'):
                self.execution.records[cur_task_id]['communication_time'] = trans_t + backhaul_delay
            return

    def update_conn_state(self):
        for a in self.agents:
            s: MecServer
            for s in self.servers:
                dis = pow((a.state.p_pos[0] - s.state.p_pos[0]) ** 2 + (a.state.p_pos[1] - s.state.p_pos[1]) ** 2, 1 / 2)
                if dis > s.com_range and s.id in a.server_list:
                    a.server_list.remove(s.id)
                if dis <= s.com_range:
                    if s.id not in a.server_list:
                        a.server_list.append(s.id)
                    s.agent_dict[a.id] = dis
                elif dis > s.com_range and a.id in s.agent_dict.keys():
                    s.agent_dict.pop(a.id)
            a.state.num_conn = len(a.server_list)
        for s in self.servers:
            s.state.num_conn = len(s.agent_dict.keys())
        # 云服务器始终可达
        for c in self.clouds:
            for a in self.agents:
                c.agent_dict[a.id] = float('inf')  # 距离标记为无穷（不影响无线传输，仅标记连接）
            c.state.num_conn = len(c.agent_dict.keys())
        for a in self.agents:
            # 动作空间: [local(1), edges(num_servers), clouds(num_clouds)]
            a.avail_action = np.zeros(len(self.servers) + len(self.clouds) + 1)
            for i in a.server_list:
                if 1 <= i <= len(self.servers) and not getattr(self.servers[i - 1], '_is_faulted', False):
                    a.avail_action[i] = 1
            a.avail_action[0] = 1
            for ci in range(len(self.clouds)):
                cloud_ok = not getattr(self.clouds[ci], '_is_faulted', False)
                if cloud_ok and getattr(self, '_cloud_requires_edge_uplink', False):
                    cloud_ok = self._nearest_reachable_edge_id(a) is not None
                if cloud_ok:
                    a.avail_action[len(self.servers) + 1 + ci] = 1

            # Logging-only snapshot: physical/comm mask BEFORE DAG hard mask.
            a._avail_before_dag = a.avail_action.copy()

            # --- AMLAS-HD: DAG-aware action mask ---
            if self._use_dag and self._use_dag_mask:
                self._apply_dag_mask(a)
            # H-DAS revision: local execution is always admissible (fallback)
            a.avail_action[0] = 1

        return

    # ========= AMLAS-HD: DAG Integration Methods =========

    def _sample_task_type(self):
        """Task.type draw. Under frozen traces uses dedicated RNG (test_seed+800000)."""
        rng = getattr(self, "_task_type_rng", None)
        if rng is not None:
            return int(rng.randint(0, 2))
        return int(np.random.randint(0, 2))

    def _generate_dag_workflows(self):
        import random as rng
        if rng.random() < self._dag_ratio / max(self.max_time, 1):
            wf_id = self.workflow_manager.next_workflow_id()
            dag_type = getattr(self, '_dag_type', 'general')
            num_tasks = getattr(self, '_dag_num_tasks', 8)
            wf = self._dag_generator.generate_workflow(
                dag_type=dag_type,
                num_tasks=num_tasks,
                workflow_id=wf_id
            )
            wf.create_time = float(self.time) * self.slot_time
            self.workflow_manager.add_workflow(wf)
            from .critical_path import compute_critical_path
            freq = getattr(self, 'server_freq_ghz', 20.0)
            
            # AMLAS-HD: Online calibration using EWMA (§4.3.2)
            exec_times = {}
            for tid, t in wf.tasks.items():
                base_est = t.compute_workload / (freq * 1e9)
                ewma_val = self.dag_task_ewma.get(str(t.task_id), base_est)
                exec_times[tid] = ewma_val

            try:
                cp, est, lst = compute_critical_path(wf.dag, exec_times)
                for tid in cp:
                    wf.tasks[tid].is_critical = True
                for tid, e in est.items():
                    if tid in wf.tasks:
                        wf.tasks[tid].est = e
                for tid, l in lst.items():
                    if tid in wf.tasks:
                        wf.tasks[tid].lst = l
            except Exception:
                pass

    def _assign_dag_tasks(self):
        """AMLAS-HD: Assign ready DAG subtasks to idle agents"""
        if not self._use_dag or self.workflow_manager is None:
            return
            
        idle_agents = [a for a in self.agents if a.id not in self._current_agent_subtasks]
        if not idle_agents:
            return
            
        ready_pool = []
        for wf in self.workflow_manager.active_workflows.values():
            for st in wf.get_ready_tasks():
                ready_pool.append((st, wf))
                
        assign_rng = getattr(self, "_assign_rng", None)
        if assign_rng is not None:
            assign_rng.shuffle(idle_agents)
        else:
            import random as rng
            rng.shuffle(idle_agents)
        
        for i in range(min(len(ready_pool), len(idle_agents))):
            st, wf = ready_pool[i]
            agent = idle_agents[i]
            
            self._current_agent_subtasks[agent.id] = (st, wf)
            # Log actual admission assignment (policy-dependent idle set; not preferred_agent_id)
            _alog = getattr(self, "_assignment_log", None)
            if _alog is not None:
                _alog.append({
                    "slot": int(self.time),
                    "workflow_id": str(getattr(wf, "workflow_id", "")),
                    "subtask_id": str(getattr(st, "task_id", "")),
                    "assigned_agent_id": int(agent.id),
                    "preferred_agent_id": getattr(wf, "preferred_agent_id", None),
                })
            
            if hasattr(self, 'execution'):
                self.execution.bind(agent, st, wf)
            else:
                if agent.task is None or agent.task._state in (2, 3):
                    agent.task = Task(agent.name, self.time, task_type=self._sample_task_type())
                agent.task.input_data = getattr(st, 'input_data', self.task_input_size)
                agent.task.exe_data = st.compute_workload
                agent.task.delay_tol = getattr(wf, 'deadline', 1.5)
            
            wf.mark_task_running(st.task_id, placement=-1, start_time=float(self.time) * self.slot_time)

    def _apply_dag_mask(self, agent):
        if agent.id not in self._current_agent_subtasks:
            return
        subtask, workflow = self._current_agent_subtasks[agent.id]
        if subtask is None or workflow is None:
            return
        from .dag_mask import compute_dag_mask
        base = agent.avail_action.copy()
        server_loads = []
        for s in self.servers:
            total_q = sum(len(q) for q in s.priority_server.priority_queues.values())
            server_loads.append(min(total_q / 20.0, 1.0))
        refined_mask = compute_dag_mask(
            base_mask=base,
            subtask=subtask,
            workflow=workflow,
            num_servers=len(self.servers),
            num_clouds=len(self.clouds),
            server_loads=server_loads,
        )
        # H-DAS revision (mask audit 2026-10-27): optional gate — only keep a
        # hard block when projected EFT exceeds the workflow/task deadline.
        # Default off so prior Flat+mask / H-DAS numbers stay reproducible.
        if getattr(self, '_dag_mask_deadline_gate', False):
            deadline = self._action_deadline(agent)
            for ai in range(len(refined_mask)):
                if base[ai] == 1 and refined_mask[ai] == 0:
                    eft = self._projected_completion_time(agent, ai)
                    if np.isfinite(eft) and eft <= deadline:
                        refined_mask[ai] = 1
            if refined_mask.sum() == 0:
                refined_mask[0] = 1
        agent.avail_action = refined_mask

    def soft_dag_features(self, agent):
        """Per-action soft DAG features [n_act, F]; zeros if no subtask / soft off."""
        import numpy as np
        n_act = len(self.servers) + len(self.clouds) + 1
        from .dag_mask import SOFT_DAG_FEAT_DIM, compute_soft_dag_features
        if not getattr(self, '_use_soft_dag_mask', False):
            return np.zeros((n_act, SOFT_DAG_FEAT_DIM), dtype=np.float32)
        if agent.id not in self._current_agent_subtasks:
            return np.zeros((n_act, SOFT_DAG_FEAT_DIM), dtype=np.float32)
        subtask, workflow = self._current_agent_subtasks[agent.id]
        if subtask is None or workflow is None:
            return np.zeros((n_act, SOFT_DAG_FEAT_DIM), dtype=np.float32)
        server_loads = []
        for s in self.servers:
            total_q = sum(len(q) for q in s.priority_server.priority_queues.values())
            server_loads.append(min(total_q / 20.0, 1.0))
        cloud_load = 0.0
        if self.clouds:
            c0 = self.clouds[0]
            # prefer explicit load obs helper fields when present
            running = float(getattr(c0, 'running_tasks', 0) or 0)
            maxc = float(getattr(c0, 'max_concurrency', 0) or 0)
            if maxc > 0:
                cloud_load = min(running / maxc, 1.0)
        efts = np.zeros(n_act, dtype=np.float32)
        for ai in range(n_act):
            t = self._projected_completion_time(agent, ai)
            efts[ai] = float(t) if np.isfinite(t) else 0.0
        base = getattr(agent, 'avail_action', None)
        if base is None:
            base = np.ones(n_act, dtype=np.float32)
        return compute_soft_dag_features(
            base_mask=np.asarray(base, dtype=np.float32),
            subtask=subtask,
            workflow=workflow,
            num_servers=len(self.servers),
            num_clouds=len(self.clouds),
            server_loads=server_loads,
            cloud_load=cloud_load,
            efts=efts,
            deadline=self._action_deadline(agent),
        )

    def update_workflow_state(self, agent, task_finished=False, task_failed=False):
        if not self._use_dag or self.workflow_manager is None:
            return
        if agent.id not in self._current_agent_subtasks:
            return
        subtask, workflow = self._current_agent_subtasks[agent.id]
        if subtask is None or workflow is None:
            return
            
        if task_finished and hasattr(agent.state, 'time_cur') and agent.state.time_cur is not None:
            cur_time = subtask.start_time + float(agent.state.time_cur)
        else:
            cur_time = float(self.time) * self.slot_time
            
        if task_finished:
            if agent.task:
                if getattr(agent.task, 'offloading_target', None) == 'local':
                    subtask.placement = 0
                elif getattr(agent.task, 'offloading_target', None) in ('edge', 'cloud'):
                    subtask.placement = agent.pending_server_id

            workflow.mark_task_finished(subtask.task_id, cur_time)
            
            if workflow.is_complete():
                agent.last_completed_workflow = workflow
            
            # AMLAS-HD: EWMA update for task duration
            alpha_ewma = 0.2
            st_id = str(subtask.task_id)
            actual_duration = max(cur_time - subtask.start_time, 0.1)
            if st_id in self.dag_task_ewma:
                self.dag_task_ewma[st_id] = (1 - alpha_ewma) * self.dag_task_ewma[st_id] + alpha_ewma * actual_duration
            else:
                self.dag_task_ewma[st_id] = actual_duration
                
        elif task_failed:
            workflow.mark_task_failed(subtask.task_id)
            
        del self._current_agent_subtasks[agent.id]
        if hasattr(self, 'execution'):
            self.execution.workflow_terminal(workflow)
        self.workflow_manager.cleanup_finished()

    def agent_utility(self, agent: MecAgent):
        # 如果任务未完成，则为0
        if agent.task is None or agent.task._state != 2:
            return 0.0
        # 时延容忍度
        tau = float(agent.state.task_delay_tol) if agent.state.task_delay_tol is not None else 0.0
        # 消耗的时间
        t_cur = float(agent.state.time_cur) if agent.state.time_cur is not None else 0.0
        # 计算满意度
        if tau > 0:
            if debug:
                if agent.task.offloading_target == 'edge':
                    print(f"agent{agent.id}:tau={tau},t_cur={t_cur},在边缘计算")
                else:
                    print(f"agent{agent.id}:tau={tau},t_cur={t_cur},在本地计算")
            val = max(1 + tau - t_cur, 1e-5)
            s_norm = log(val) / log(1 + tau)
        else:
            s_norm = 0.0
        # 计算成本
        if agent.task.offloading_target == 'edge':  # 边缘
            c_norm = agent.task.cost_total / agent.agent_cost_max
        else:  # 本地
            c_norm = agent.state.energy_cur / agent.state.energy_const
        agent.task.c_norm = c_norm

        # 返回utility
        theta = float(self.sat_weight)
        u = theta * s_norm - (1.0 - theta) * c_norm
        agent.ag_utility = u
        return u

    def _server_near_deadline_total(self, server: MecServer, status: dict):
        nd = status.get('near_deadline', {})
        return float(nd.get('high', 0) + nd.get('medium', 0) + nd.get('low', 0))

    def server_utility(self, agent: MecAgent):
        sid = agent.pending_server_id
        if sid <= len(self.servers):
            target_node = self.servers[sid - 1]
        else:
            target_node = self.clouds[sid - 1 - len(self.servers)]
            
        s_norm = agent.task.cost_total / (self.server_cost_max * target_node.freq * 1e-9)
        c_norm = agent.state.energy_cur / target_node.energy_const

        util = target_node.weight * s_norm - (1 - target_node.weight) * c_norm

        agent.ser_utility = util
        return util

    def total_objective(self):
        og = 0.0
        server_utils = {}
        for agent in self.agents:
            if not hasattr(self, '_ended_agents_ids_step') or agent.id not in getattr(self, '_ended_agents_ids_step'):
                continue
            if agent.task.offloading_target in ('edge', 'cloud'):
                u_agent = self.agent_utility(agent)
                u_server = self.server_utility(agent)
                server_utils[agent.pending_server_id] = u_server
                current_util = 1.0 * (u_agent + u_server)
                og += current_util
                agent.task.utility_total = current_util
            else:
                u_agent = self.agent_utility(agent)
                # 本地不计服务器效用
                current_util = 1.0 * (u_agent + 0.0)
                og += current_util
                agent.task.utility_total = current_util
            self.compute_overall_goals(agent)
        return og, server_utils

    def compute_utilities_and_update_visualizer(self):
        if self._cache_agent_utils is None or self._cache_server_utils is None or self._cache_og_total is None:
            self._cache_agent_utils = [float(a.last_utility) if a.last_utility is not None else 0.0 for a in self.agents]
            self._cache_og_total, self._cache_server_utils = self.total_objective()
        metrics = {
            'agent_utility_mean': float(np.mean(self._cache_agent_utils)) if len(self._cache_agent_utils) > 0 else 0.0,
            'agent_utility_values': self._cache_agent_utils,
            'server_utility': self._cache_server_utils,
            'og_total': float(self._cache_og_total)
        }
        if hasattr(self, 'visualizer') and self.visualizer:
            self.visualizer.update(self.servers, self.time, self.agents, metrics)

    def compute_utilities_cache(self):
        ended_agents = [a for a in self.agents if hasattr(self, '_ended_agents_ids_step') and a.id in getattr(self, '_ended_agents_ids_step')]
        self._cache_agent_utils = [float(a.last_utility) if a.last_utility is not None else 0.0 for a in ended_agents]
        self._cache_og_total, self._cache_server_utils = self.total_objective()

    def compute_overall_goals(self, agent: MecAgent):
        # 权重
        w_1 = 0.7
        w_2 = 1 - w_1
        k = 1

        #
        s = 1 / (1 + (math.e ** (k * (agent.state.time_cur - agent.task.delay_tol))))
        c = agent.state.energy_cur / agent.state.energy_const

        #
        og = w_1 * s - w_2 * c
        agent.state.og = og

    # ========= AMLAS-HD: 工作流扩展指标（§5.1.6）=========

    def get_cloud_utilization_rate(self) -> float:
        """云使用率 (CUR): 卸载到云端的任务占总任务比例"""
        total = 0
        cloud_count = 0
        for a in self.agents:
            if a.task and a.task._state in (2, 3):  # 已完成或已失败
                total += 1
                if a.task.offloading_target == 'cloud':
                    cloud_count += 1
        return cloud_count / max(total, 1)

    def get_edge_load_balance_index(self) -> float:
        """边缘负载均衡度 (ELBI): 各边缘服务器队列长度的标准差（越小越均衡）"""
        return getattr(self, '_current_elbi', 0.0)

    def get_cross_device_communication(self) -> float:
        """跨设备通信开销 (CDC): 平均每个 DAG 工作流跨设备传输的数据量 (KB)"""
        if not self._use_dag or self.workflow_manager is None or not self.workflow_manager.completed_workflows:
            return 0.0
        total_cdc = 0.0
        for wf in self.workflow_manager.completed_workflows:
            for tid, task in wf.tasks.items():
                total_cdc += wf.get_data_transfer_size(tid)
        return total_cdc / max(len(self.workflow_manager.completed_workflows), 1)
