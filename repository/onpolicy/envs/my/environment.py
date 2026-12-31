import random
from typing import Union, List

import gym
import numpy as np
from gym import spaces
from .core import MecWorld, MecAgent


class MultiAgentMecEnv(gym.Env):
    agents: list[MecAgent]
    world: MecWorld
    metadata = {
        'render.modes': ['human', 'rgb_array']
    }

    def __init__(self, world: MecWorld, reset_callback=None, reward_callback=None,
                 observation_callback=None, info_callback=None,
                 done_callback=None, discrete_action=True, benchmark=False):

        self.world = world
        self.agents = self.world.agents_list
        self.servers = self.world.servers_list
        self.agent_num = len(self.agents)
        self.n = self.agent_num
        self.server_num = len(self.servers)
        # Opt-in M-agnostic interface (grid_interface): pad the edge dimension to
        # a fixed width so one policy can cover M <= max_servers.  0 = legacy.
        self._max_servers = max(0, int(getattr(self.world, '_max_servers', 0) or 0))
        self._act_edges = max(self.server_num, self._max_servers)
        self._num_clouds = int(getattr(self.world, 'num_clouds', 0) or 0)
        # scenario callbacks
        self.reset_callback = reset_callback  # 传入了一个方法，reset调用函数
        self.reward_callback = reward_callback  # 传入了一个方法，reward调用函数
        self.observation_callback = observation_callback  # 传入了一个获取状态的方法，observation调用函数
        self.info_callback = info_callback  # None
        self.done_callback = done_callback
        # environment parameters
        self.discrete_action_space = discrete_action
        # if true, action is a number 0...N, otherwise action is a one-hot N-dimensional vector
        self.discrete_action_input = True

        self.benchmark = benchmark

        self.shared_reward = world.collaborative if hasattr(
            world, 'collaborative') else False

        # configure spaces
        self.action_space = []
        self.observation_space = []  # [40, 40,..., 40]
        self.share_observation_space = []
        share_obs_dim = 0
        for agent in self.agents:
            total_action_space = []
            # 动作空间: local(1) + edges(num_servers) + clouds(num_clouds)
            num_clouds = getattr(self.world, 'num_clouds', 0)
            offload_action_space = spaces.Discrete(self._act_edges + num_clouds + 1)
            total_action_space.append(offload_action_space)
            # power_action_space = spaces.Box(low=0, high=1, shape=(world.dim_power,))
            if len(total_action_space) > 1:
                if all([isinstance(act_space, spaces.Discrete) for act_space in total_action_space]):
                    act_space = spaces.MultiDiscrete([[0, act_space.n - 1] for act_space in total_action_space])
                else:
                    # 否则，创建一个`spaces.Tuple`对象，其中包含所有的动作空间。
                    act_space = tuple(total_action_space)
                self.action_space.append(act_space)
            else:
                self.action_space.append(total_action_space[0])

            # observation space
            obs_dim = len(self._get_obs(agent))  # padded width when --max_servers is on
            share_obs_dim += obs_dim
            self.observation_space.append(spaces.Box(low=-np.inf, high=+np.inf, shape=(obs_dim,)))
            num_clouds = getattr(self.world, 'num_clouds', 0)
            agent.action.offload = np.zeros(self.world.num_servers + num_clouds)

        self.share_observation_space = [spaces.Box(
            low=-np.inf, high=+np.inf, shape=(share_obs_dim,), dtype=np.float32) for _ in range(self.n)]

    def seed(self, seed=None):
        if seed is None:
            np.random.seed(1)
        else:
            np.random.seed(seed)
            random.seed(seed)

    def step(self, action_n):
        reward_n = []
        obs_n = []
        done_n = []
        info_n = []

        # set action for each agent
        for i, agent in enumerate(self.agents):
            self._set_action(action_n[i], agent, self.world)

        num_clouds = getattr(self.world, 'num_clouds', 0)
        num_servers = self.world.num_servers
        # 统计卸载到边缘服务器的数量
        edge_actions = np.sum(action_n, axis=0)[1:num_servers + 1]
        for i, server in enumerate(self.servers):
            server.state.num_offload = edge_actions[i]
        # 统计卸载到云服务器的数量（padded 接口下云动作位于 _act_edges 之后）
        if num_clouds > 0:
            cloud_actions = np.sum(action_n, axis=0)[self._act_edges + 1:self._act_edges + 1 + num_clouds]
            for ci, cloud in enumerate(self.world.clouds):
                cloud.state.num_offload = cloud_actions[ci] if ci < len(cloud_actions) else 0

        self.world.step()

        for i, agent in enumerate(self.agents):
            # 检测卸载类型: local / edge / cloud
            offload_part = action_n[i][1:]  # 去掉 local
            if sum(offload_part) > 0:
                offload_idx = int(np.argmax(offload_part))  # 0-based
                server_id_1based = offload_idx + 1
                if server_id_1based > num_servers:
                    # 云卸载
                    action_type = 2
                    offload_s_id = server_id_1based
                else:
                    # 边缘卸载
                    action_type = 1
                    offload_s_id = server_id_1based
                trans_rate = float(agent.state.trans_rate) if agent.state.trans_rate is not None else 0.0
                p_weight = float(agent.state.trans_pow)
            else:
                offload_s_id = 0
                action_type = 0
                trans_rate = 0.0
                p_weight = 1.0
            obs_n.append(self._get_obs(agent))
            done_n.append(self._get_done(agent))
            
            # 计算 OG (Utility)
            u_agent = self.world.agent_utility(agent)
            u_server = 0.0
            # 只有在任务卸载到边缘或云端且任务已完成时，才计算服务器效用
            if agent.task.offloading_target in ('edge', 'cloud') and agent.pending_server_id and getattr(agent.task, '_state', 0) == 2:
                u_server = self.world.server_utility(agent)
            
            objective_cur = u_agent + u_server
            agent.task.utility_total = objective_cur
            
            env_info = [float(agent.state.epi_energy), float(agent.state.time_cur), float(objective_cur), float(action_type), float(offload_s_id), float(trans_rate)]
            env_info.append(float(self.world.step_success_count))
            env_info.append(float(self.world.step_fail_count))
            env_info.append(float(agent.ag_utility))
            env_info.append(float(agent.ser_utility))
            env_info.append(float(agent.task.utility_total))
            # 追加 L1, L2, L3 奖励
            env_info.append(float(getattr(agent.state, 'r_task', 0.0)))      # index 11
            env_info.append(float(getattr(agent.state, 'r_workflow', 0.0)))  # index 12
            env_info.append(float(getattr(agent.state, 'r_system', 0.0)))    # index 13
            info_n.append(env_info)

        if hasattr(self.world, 'compute_utilities_cache'):
            self.world.compute_utilities_cache()

        for agent in self.agents:
            reward_n.append([self._get_reward(agent)])

        # 计算效用并更新可视化（使用最新的能耗/时延与队列状态）
        if hasattr(self.world, 'compute_utilities_and_update_visualizer'):
            self.world.compute_utilities_and_update_visualizer()

        if self.shared_reward:
            reward = np.sum(reward_n)
            reward_n = [[reward]] * self.n
        
        share_obs = []

        avail_actions = []
        for agent in self.agents:
            avail_actions.append(self._pad_avail(agent.avail_action))

        return obs_n, share_obs, reward_n, done_n, info_n, avail_actions

    # obs, share_obs, rews, dones, infos, available_actions
    def _set_action(self, action: list, agent, world: MecWorld):
        """Decode a (possibly padded) one-hot action into the native action."""
        m = int(world.num_servers)
        c = int(getattr(world, 'num_clouds', 0))
        mm = int(self._act_edges)
        action = np.asarray(action).ravel()
        agent.action.local = action[0]
        if mm > m:
            # padded layout: [local, edge(1..mm), cloud(mm+1..mm+c)]
            native = np.asarray(action[1:1 + m], dtype=float)
            clouds = np.asarray(action[1 + mm:1 + mm + c], dtype=float)
            agent.action.offload = np.concatenate([native, clouds])
        else:
            agent.action.offload = action[1:1 + m + c]

    def _get_info(self, agent):
        if self.info_callback is None:
            return {}
        # 如果`self.info_callback`不是`None`，则调用`self.info_callback`方法，该方法接受两个参数：`agent`和`self.world`。
        # 该方法应返回一个包含有关代理和世界的信息的字典。
        return self.info_callback(agent, self.world)

    def reset(self):
        # reset world
        self.reset_callback(self.world)
        # record observations for each agent
        obs_n = []
        share_obs = []
        self.agents = self.world.agents_list
        # Per-episode grid mix may have rebuilt the edge-server list.
        self.servers = self.world.servers_list
        self.server_num = len(self.servers)
        for agent in self.agents:
            obs_n.append(self._get_obs(agent))
        avail_actions = []
        for agent in self.agents:
            avail_actions.append(self._pad_avail(agent.avail_action))
        return obs_n, share_obs, avail_actions
    # get observation for a particular agent
    # 获取指定智能体对环境的观测
    def _get_obs(self, agent):
        # 用于获取特定智能体的观测值
        if self.observation_callback is None:
            return np.zeros(0)
        obs = self.observation_callback(agent, self.world)
        obs = np.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=0.0)
        from onpolicy.envs.my.grid_interface import pad_observation
        return pad_observation(obs, self.world.num_servers, self._act_edges, self._num_clouds)

    def _pad_avail(self, mask):
        from onpolicy.envs.my.grid_interface import pad_available
        return pad_available(mask, self.world.num_servers, self._act_edges, self._num_clouds)

    # get dones for a particular agent
    def _get_done(self, agent):
        if self.done_callback is None:
            if agent.state.finish == True:
                return True
            else:
                return False
        return self.done_callback(self.world)

    # get reward for a particular agent
    # 获取指定智能体对环境的奖励
    def _get_reward(self, agent):
        if self.reward_callback is None:
            return 0.0
        return self.reward_callback(agent, self.world)
