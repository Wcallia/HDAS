import numpy as np
from onpolicy.envs.my.core import MecWorld, MecAgent, MecServer, CloudServer
from onpolicy.envs.my.visualize import QueueVisualizer
from onpolicy.envs.my.scenario import BaseScenario


class Scenario(BaseScenario):

    def make_world(self, args):
        # make mec world
        world = MecWorld()
        world._scenario_args = args
        if bool(getattr(args, 'c0_r1_protocol', False)):
            from onpolicy.envs.my.c0_r1_protocol import install_on_world
            install_on_world(world, args)
            world._c0_r1_wsr_reward = bool(getattr(args, 'c0_r1_wsr_reward', True))
        world.avg_energy = 60.0  # J
        world.max_time = args.episode_length
        world.max_energy = 50  # in J
        world.avg_energy = world.max_energy / world.max_time
        world.trade_lambda = 8
        world.ly_coe = 0.001
        world.noise_in_DBm = -113
        world.bandwidth = 20e6  # 1MHz
        world.p_max = 1  # 1mW
        world.vehicle_speed = getattr(args, 'vehicle_speed', 10.0)
        world.task_input_size = getattr(args, 'task_input_size', 800)
        workshop_size = float(getattr(args, 'workshop_size', 400.0))
        if workshop_size <= 0:
            raise ValueError("workshop_size must be positive")
        world.x_range = workshop_size
        world.y_range = workshop_size
        world.edge_communication_range = float(getattr(args, 'edge_communication_range', 160.0))

        edge_freq_min = float(getattr(args, 'edge_freq_min', 2.0))
        edge_freq_max = float(getattr(args, 'edge_freq_max', 10.0))
        robot_freq_min = float(getattr(args, 'robot_freq_min', 0.5))
        robot_freq_max = float(getattr(args, 'robot_freq_max', 1.0))
        if edge_freq_min <= 0 or edge_freq_max < edge_freq_min:
            raise ValueError("edge frequency range must satisfy 0 < min <= max")
        if robot_freq_min <= 0 or robot_freq_max < robot_freq_min:
            raise ValueError("robot frequency range must satisfy 0 < min <= max")
        # The maximum edge frequency is the reference used by the DAG critical-path estimator.
        world.server_freq_ghz = edge_freq_max




        # add agents
        num_users = args.num_agents
        # agent number
        world.num_users = num_users
        # add edge users
        world.agents = [MecAgent() for i in range(num_users)]  # 鍒濆鍖栫幆澧冧腑鎵€鏈夌殑agent
        world.dim_offload = len(world.agents)

        for i, agent in enumerate(world.agents):
            agent.name = 'UE %d' % i
            agent.type = 'user'
            agent.id = i
            agent.size = 0.15
            if num_users == 1:
                agent.freq = 0.5 * (robot_freq_min + robot_freq_max) * 1e9
            else:
                agent.freq = np.linspace(robot_freq_min, robot_freq_max, num_users)[i] * 1e9

        # add mec server
        num_servers = int(getattr(args, 'num_servers', 4))
        if num_servers < 1:
            raise ValueError("num_servers must be >= 1")
        world.num_servers = num_servers
        # Opt-in M-agnostic interface width (0 = disabled).  When set, the
        # environment pads observations/masks/action slots to this edge count so
        # one H-DAS policy can be trained/evaluated across smaller M values.
        world._max_servers = int(getattr(args, 'max_servers', 0) or 0)
        # The exploratory grid mix rebuilds the edge list every episode, so the
        # initial CLI count is only the construction-time default.
        world._grid_can_resize_servers = bool(getattr(args, 'train_grid_mix', False))
        if num_servers == 1:
            edge_freqs_ghz = np.array([0.5 * (edge_freq_min + edge_freq_max)])
        else:
            edge_freqs_ghz = np.linspace(edge_freq_min, edge_freq_max, num_servers)
        world.edge_freqs_ghz = edge_freqs_ghz.tolist()
        world.servers = [MecServer(freq_ghz * 1e9) for freq_ghz in edge_freqs_ghz]
        mec_server: MecServer
        for i, mec_server in enumerate(world.servers):
            mec_server.name = 'UAV %d' % (i + 1)
            mec_server.type = 'server'
            mec_server.id = i + 1
            mec_server.priority_server.server_id = mec_server.id
            mec_server.size = 0.25
            mec_server.com_range = world.edge_communication_range

        # add cloud server(s)
        num_clouds = getattr(args, 'num_clouds', 1)
        cloud_freq = getattr(args, 'cloud_freq', 50.0) * 1e9
        cloud_latency = getattr(args, 'cloud_latency', 0.03)
        cloud_batch_size = getattr(args, 'cloud_batch_size', 64)
        cloud_max_wait = getattr(args, 'cloud_max_wait', 2)
        world.num_clouds = num_clouds
        world.clouds = [CloudServer(freq=cloud_freq, cloud_latency=cloud_latency, batch_size_limit=cloud_batch_size, max_wait_slots=cloud_max_wait) for _ in range(num_clouds)]
        for ci, cloud in enumerate(world.clouds):
            cloud.name = f'Cloud {ci}'
            cloud.type = 'cloud'
            cloud.id = num_servers + 1 + ci  # ID follows edge servers
            cloud.priority_server.server_id = cloud.id
            cloud.state.p_pos = [0.5 * workshop_size, 0.5 * workshop_size, 0]

        # --- AMLAS-HD: DAG Workflow Setup ---
        world._use_dag = getattr(args, 'use_dag', False)
        # --dag_mask_mode {hard,soft,off}; --no_dag_mask forces off for legacy ablations.
        _mode = str(getattr(args, 'dag_mask_mode', 'hard') or 'hard')
        if not getattr(args, 'use_dag_mask', True):
            _mode = 'off'
        world._dag_mask_mode = _mode
        world._use_dag_mask = (_mode == 'hard')  # hard zeros only in hard mode
        world._use_soft_dag_mask = (_mode == 'soft')
        world._dag_mask_deadline_gate = bool(getattr(args, 'dag_mask_deadline_gate', False))
        world._use_load_mask = getattr(args, 'use_load_mask', False)
        world._cloud_requires_edge_uplink = bool(getattr(args, 'cloud_requires_edge_uplink', False))
        world._cdc_count_cloud_transfer = bool(getattr(args, 'cdc_count_cloud_transfer', False))
        world._cloud_cost_weight = float(getattr(args, 'cloud_cost_weight', 0.0) or 0.0)
        world._assign_before_decision = bool(getattr(args, 'assign_before_decision', False))
        world._fix_cloud_load_obs = bool(getattr(args, 'fix_cloud_load_obs', False))
        world._rich_obs = bool(getattr(args, 'rich_obs', False))
        world._obs_remaining_deadline = bool(getattr(args, 'obs_remaining_deadline', False))
        for cloud in world.clouds:
            cloud.max_concurrency = int(getattr(args, 'cloud_max_concurrency', 0) or 0)
            cloud.backhaul_mbps = float(getattr(args, 'cloud_backhaul_mbps', 0.0) or 0.0)
        world._use_reward_shaping = getattr(args, 'use_reward_shaping', False)
        if world._use_dag:
            from onpolicy.envs.my.dag_workflow import WorkflowManager
            from onpolicy.envs.my.dag_generator import DAGGenerator
            world.workflow_manager = WorkflowManager()
            world._dag_generator = DAGGenerator(seed=getattr(args, 'seed', 1),
                                                deadline_slack=float(getattr(args, 'deadline_slack', 5.0)))
            world._dag_ratio = getattr(args, 'dag_ratio', 0.3)
            world._workflow_trace_dir = str(getattr(args, 'workflow_trace_dir', '') or '')
            world._dag_num_tasks = getattr(args, 'dag_num_tasks', 8)
            world._dag_type = getattr(args, 'dag_type', 'general')

        # --- Reward Weight Sensitivity (搂5.4) ---
        world._omega_1 = getattr(args, 'omega_1', 1.0)
        world._omega_2 = getattr(args, 'omega_2', 1.0)
        world._gamma_wf = getattr(args, 'gamma_wf', 0.5)
        world._gamma_sys = getattr(args, 'gamma_sys', 0.3)

        # make initial conditions
        self.reset_world(world)
        world.visualizer = QueueVisualizer(use_wandb=args.use_wandb)
        if hasattr(world.servers[0], 'priority_server'):
            world.slot_time = float(world.servers[0].priority_server.slot_time)
        if getattr(args, 'fix_edge_queue', False):
            for s in world.servers:
                s.priority_server.realtime = True
        if not getattr(world, '_grid_can_resize_servers', False):
            assert len(world.servers_list) == num_servers
        return world

    def reset_world(self, world: MecWorld):
        """
        閲嶈鍩虹珯銆佹櫤鑳戒綋浣嶇疆銆侀€氫俊鐘舵€佺瓑
        """
        world.time = 0
        # C0-R1 opt-in: re-init protocol episode state (no-op if flag off)
        try:
            from onpolicy.envs.my.c0_r1_protocol import on_reset as _c0_r1_on_reset, enabled as _c0_r1_enabled
            if _c0_r1_enabled(getattr(world, '_scenario_args', None)) or getattr(world, '_c0_r1_protocol', False):
                _c0_r1_on_reset(world, getattr(world, '_scenario_args', world))
        except Exception:
            pass
        # P5 path A: optional per-episode exogenous scenario mix (default off)
        try:
            from onpolicy.envs.my.train_scenario_mix import apply_on_reset as _mix_on_reset
            _mix_on_reset(world, getattr(world, '_scenario_args', world))
        except Exception:
            pass
        world._current_agent_subtasks = {}
        from onpolicy.envs.my.execution_lifecycle import reset_execution
        reset_execution(world)
        world._preassigned_for = None
        world.dag_task_ewma = {}
        for agent in world.agents:
            agent.utility_history = []
            agent.last_utility = None
            agent.last_completed_workflow = None
            agent.pending_offload_task_id = None
            agent.pending_server_id = None
            agent._cloud_submitted_step = None
            agent.state.time_cur = None
            agent.state.epi_energy = 0.0
            agent.state.r_task = agent.state.r_workflow = agent.state.r_system = 0.0
        # set deterministic server positions; M=4 preserves the original layout
        side = float(world.x_range)
        base_positions = [
            [0.25 * side, 0.25 * side, 15],
            [0.75 * side, 0.25 * side, 15],
            [0.25 * side, 0.75 * side, 15],
            [0.75 * side, 0.75 * side, 15],
        ]
        if len(world.servers_list) <= len(base_positions):
            server_positions = base_positions[:len(world.servers_list)]
        else:
            server_positions = list(base_positions)
            grid_side = int(np.ceil(np.sqrt(len(world.servers_list))))
            xs = np.linspace(0.15 * side, 0.85 * side, grid_side)
            ys = np.linspace(0.15 * side, 0.85 * side, grid_side)
            for y in ys:
                for x in xs:
                    pos = [float(x), float(y), 15]
                    if pos not in server_positions:
                        server_positions.append(pos)
                    if len(server_positions) >= len(world.servers_list):
                        break
                if len(server_positions) >= len(world.servers_list):
                    break
        for server, pos in zip(world.servers_list, server_positions):
            server.state.p_pos = pos
        
        for s in world.servers:
            s.reset()
        for c in world.clouds:
            c.reset()
        if hasattr(world, 'workflow_manager') and world.workflow_manager is not None:
            world.workflow_manager.reset()
        # Under frozen-trace flag, initial positions use dedicated test_seed stream.
        _pos_rng = getattr(world, "_init_pos_rng", None)

        if hasattr(world, 'visualizer') and world.visualizer:
            world.visualizer.reset()

        # random properties for agents
        for i in range(0, world.num_users):
            world.agents[i].color = np.array([0.85, 0.35, 0.35])

        # set random initial states
        agent: MecAgent
        corridor_low = 0.40 * float(world.x_range)
        corridor_high = 0.60 * float(world.x_range)
        for agent in world.agents:
            # - `(-1, +1, world.dim_p)`锛氳〃绀虹敓鎴愮殑闅忔満鏁拌寖鍥村湪-1鍒?1涔嬮棿锛屾暟缁勭殑闀垮害涓篳world.dim_p`銆?            # initial users' position state
            x_choice = (int(_pos_rng.randint(0, 10)) if _pos_rng is not None else int(np.random.randint(low=0, high=10)))
            y_choice = (int(_pos_rng.randint(0, 10)) if _pos_rng is not None else int(np.random.randint(low=0, high=10)))
            speed = world.vehicle_speed
            agent.state.max_vel = speed * 1.5
            if x_choice % 2:
                if y_choice % 2:
                    # x濂囨暟锛寉濂囨暟锛屼粠閬撹矾鍙充晶鍑哄彂
                    agent.state.p_pos[0] = world.x_range
                    agent.state.p_pos[1] = (_pos_rng.uniform(corridor_low, corridor_high) if _pos_rng is not None else np.random.uniform(corridor_low, corridor_high))
                    agent.state.p_pos[2] = 0
                    agent.state.p_vel = [-speed, 0, 0]
                else:
                    # x濂囨暟锛寉鍋舵暟锛屼粠閬撹矾宸︿晶鍑哄彂
                    agent.state.p_pos[0] = 0
                    agent.state.p_pos[1] = (_pos_rng.uniform(corridor_low, corridor_high) if _pos_rng is not None else np.random.uniform(corridor_low, corridor_high))
                    agent.state.p_pos[2] = 0
                    agent.state.p_vel = [speed, 0, 0]
            else:
                if y_choice % 2:
                    # x鍋舵暟锛寉濂囨暟锛屼粠閬撹矾涓婃柟鍑哄彂
                    agent.state.p_pos[0] = (_pos_rng.uniform(corridor_low, corridor_high) if _pos_rng is not None else np.random.uniform(corridor_low, corridor_high))
                    agent.state.p_pos[1] = world.y_range
                    agent.state.p_pos[2] = 0
                    agent.state.p_vel = [0, -speed, 0]
                else:
                    # x鍋舵暟锛寉鍋舵暟锛屼粠閬撹矾涓嬫柟鍑哄彂
                    agent.state.p_pos[0] = (_pos_rng.uniform(corridor_low, corridor_high) if _pos_rng is not None else np.random.uniform(corridor_low, corridor_high))
                    agent.state.p_pos[1] = 0
                    agent.state.p_pos[2] = 0
                    agent.state.p_vel = [0, speed, 0]
            
            agent.state.mu = getattr(world, 'mobility_mu', 0.5)

            # initial channel state
            world.update_agent_channel_state(agent)
            # initial task state
            if agent.task:
                agent.task.input_data = world.task_input_size
            world.update_agent_task_state(agent)
        world.update_conn_state()

    @staticmethod
    def reward(agent: MecAgent, world: MecWorld):
        # C0-R1 WSR diagnostic reward (opt-in): broadcast 1/N once per on-time success.
        if getattr(world, '_c0_r1_protocol', False) and getattr(world, '_c0_r1_wsr_reward', True):
            from onpolicy.envs.my.c0_r1_protocol import collect_wsr_step_reward
            if getattr(world, '_c0_r1_reward_slot', None) != int(world.time):
                r_team, info = collect_wsr_step_reward(world)
                world._c0_r1_reward_slot = int(world.time)
                world._c0_r1_reward_cache = float(r_team)
                world._c0_r1_reward_info = info
            r = float(getattr(world, '_c0_r1_reward_cache', 0.0))
            agent.state.r_task = 0.0
            agent.state.r_workflow = r
            agent.state.r_system = 0.0
            return r
        # 缁熶竴濂栧姳鍑芥暟锛欰MLAS 鍜?AMLAS-HD 鍧囦娇鐢?RewardShaper (搂5.4 鏂规 B2)
        from onpolicy.envs.my.reward_shaping import RewardShaper
        if not hasattr(world, '_reward_shaper'):
            world._reward_shaper = RewardShaper(
                gamma_wf=getattr(world, '_gamma_wf', 0.5),
                gamma_sys=getattr(world, '_gamma_sys', 0.3),
            )
        shaper = world._reward_shaper

        # 鑾峰彇褰撳墠 agent 瀵瑰簲鐨勫伐浣滄祦 (濡傛湁)
        workflow = getattr(agent, 'last_completed_workflow', None)
        if workflow is not None:
            agent.last_completed_workflow = None

        # 璁＄畻涓夊眰濂栧姳鍒嗛噺
        r_task = shaper.get_task_reward(agent)
        r_workflow = shaper.get_workflow_reward(agent, workflow)
        r_system = shaper.get_system_reward(world)

        # 淇濆瓨鍒嗛噺鍒?agent 鐘舵€?        agent.state.r_task = r_task
        agent.state.r_workflow = r_workflow
        agent.state.r_system = r_system

        # 浣跨敤鍙厤缃潈閲嶇粍鍚堬細R = 蠅1路r_task + 纬_wf路r_workflow + 蠅2路r_system
        omega_1 = getattr(world, '_omega_1', 1.0)
        omega_2 = getattr(world, '_omega_2', 1.0)
        gamma_wf = getattr(world, '_gamma_wf', 0.5)

        reward = omega_1 * r_task + gamma_wf * r_workflow + omega_2 * r_system
        cost_w = float(getattr(world, '_cloud_cost_weight', 0.0) or 0.0)
        cloud_pen = 0.0
        if cost_w > 0.0 and getattr(agent, '_cloud_submitted_step', None) == world.time:
            cloud_pen = cost_w
            reward -= cost_w
        # Logging-only: per-step reward components (enabled under frozen-trace eval).
        rlog = getattr(world, '_reward_comp_log', None)
        if rlog is not None:
            rlog.append({
                'slot': int(world.time),
                'agent_id': int(agent.id),
                'r_task': float(r_task),
                'r_workflow': float(r_workflow),
                'r_system': float(r_system),
                'omega_1': float(omega_1),
                'gamma_wf': float(gamma_wf),
                'omega_2': float(omega_2),
                'cloud_cost_penalty': float(cloud_pen),
                'r_total': float(reward),
                'has_workflow_terminal': bool(workflow is not None),
            })
        return reward

    @staticmethod
    def observation(agent: MecAgent, world: MecWorld):
        i_mb = float(agent.state.task_i_s if agent.state.task_i_s is not None else 0.0) / 1e6
        i_mb = float(np.clip(i_mb, 0.0, 200.0))
        e_gcy = float(agent.state.task_e_s if agent.state.task_e_s is not None else 0.0) / 1e9
        e_gcy = float(np.clip(e_gcy, 0.0, 100.0))
        tau_s = float(agent.state.task_delay_tol if agent.state.task_delay_tol is not None else 0.0)
        tau_norm = float(np.clip(tau_s / 2.0, 0.0, 1.0))
        # P2: remaining time to the bound workflow's absolute deadline (legal at decision time).
        _rem = None
        _cur = getattr(world, '_current_agent_subtasks', {}).get(agent.id) if hasattr(world, '_current_agent_subtasks') else None
        if _cur is not None and _cur[1] is not None and getattr(_cur[1], 'deadline', None) is not None:
            _now = float(world.time) * float(world.slot_time)
            _rem = float(_cur[1].create_time) + float(_cur[1].deadline) - _now
        _gen = getattr(world, '_dag_generator', None)
        _dmax = float(_gen.deadline_range[1]) if _gen is not None and hasattr(_gen, 'deadline_range') else 10.0
        _tau_rem = float(np.clip(_rem / _dmax, 0.0, 1.0)) if _rem is not None else 0.0
        if getattr(world, '_obs_remaining_deadline', False):
            tau_norm = _tau_rem
        Scenario._p2_log_feature(world, agent, _rem, tau_s, _tau_rem)
        q_left = float(agent.state.task_q_left if agent.state.task_q_left is not None else 0.0)
        q_left = float(np.clip(q_left, 0.0, 1e6))
        pg_list = []
        if agent.state.power_gain is not None:
            for pg in agent.state.power_gain.values():
                pg_db = 10.0 * np.log10(pg + 1e-12)
                pg_norm = (pg_db + 120.0) / 100.0
                pg_list.append(float(np.clip(pg_norm, 0.0, 1.0)))
        else:
            pg_list = [0.0] * len(world.servers_list)
        
        # Add Position and Velocity to Observation
        # Normalize position to [0, 1] (assuming 1000x1000 map)
        pos_x = agent.state.p_pos[0] / 1000.0
        pos_y = agent.state.p_pos[1] / 1000.0
        
        # Normalize velocity (assuming max speed around 20 m/s)
        norm_factor = getattr(world, 'vehicle_speed', 10.0) * 2.0
        vel_x = agent.state.p_vel[0] / norm_factor
        vel_y = agent.state.p_vel[1] / norm_factor
        
        # 浜戞湇鍔″櫒闃熷垪璐熻浇鎸囩ず
        cloud_load = []
        for c in world.clouds:
            if getattr(world, '_fix_cloud_load_obs', False):
                cloud_load.append(c.load_index())
            else:  # legacy: attribute does not exist on PriorityQueueServer -> always 0
                q_len = len(c.priority_server.task_queue) if hasattr(c.priority_server, 'task_queue') else 0
                cloud_load.append(float(np.clip(q_len / 20.0, 0.0, 1.0)))

        # Construct observation vector
        # [InputSize, ExeSize, DelayTol, QueueLeft, PowerGains..., CloudLoad..., PosX, PosY, VelX, VelY]
        obs = np.array([i_mb, e_gcy, tau_norm, q_left] + pg_list + cloud_load + [pos_x, pos_y, vel_x, vel_y], dtype=np.float32)
        if getattr(world, '_rich_obs', False):
            obs = np.concatenate([obs, np.asarray(Scenario._rich_features(agent, world), dtype=np.float32)])
        obs = np.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=0.0)
        return obs

    @staticmethod
    def _p2_log_feature(world, agent, rem, tau_s, tau_rem):
        """Side-effect-only feature logging (env P2_FEATURE_LOG). Never alters obs or scheduling."""
        import os
        path = os.environ.get('P2_FEATURE_LOG')
        if not path or rem is None:
            return
        key = (id(world), int(world.time), int(agent.id))
        seen = getattr(world, '_p2_logged', None)
        if seen is None:
            seen = set(); world._p2_logged = seen
        if key in seen:
            return
        seen.add(key)
        with open(path, 'a', encoding='utf-8') as f:
            f.write(f"{int(world.time)},{int(agent.id)},{rem:.6f},{float(np.clip(tau_s / 2.0, 0.0, 1.0)):.6f},{tau_rem:.6f}\n")

    @staticmethod
    def _rich_features(agent, world):
        """HEFT-style decision features (same estimator as HEFT/_projected_completion_time)."""
        squash = lambda t: float(t / (1.0 + t)) if np.isfinite(t) and t >= 0 else 1.0
        n_act = 1 + len(world.servers) + len(world.clouds)
        has_task = agent.state.task_e_s is not None and float(agent.state.task_e_s) > 0
        eft = [squash(world._projected_completion_time(agent, a)) if has_task else 0.0 for a in range(n_act)]
        edge_wait = [squash(world._edge_queue_wait_time(s)) for s in world.servers]
        backlog = []
        for c in world.clouds:
            now_t = c.priority_server.current_slot * c.priority_server.slot_time
            backlog.append(squash(c.upload_delay(0.0, now_t)))
        return eft + edge_wait + backlog

    @staticmethod
    def done(world: MecWorld):
        # Must return a real bool so ShareDummyVecEnv/ShareSubprocVecEnv auto-reset fires.
        # C0-R1: true terminal only after arrival stop + drain horizon (not mere time>=200).
        if getattr(world, '_c0_r1_protocol', False):
            from onpolicy.envs.my.c0_r1_protocol import update_episode_done, is_episode_done
            update_episode_done(world)
            return bool(is_episode_done(world))
        return bool(world.time >= world.max_time)

    @staticmethod
    def info(agent, world):
        info = [agent.state.epi_energy, agent.state.time_cur]

        return info
        return info
