"""
Meta-Controller (L3 系统级决策层)
参考论文第四章 §4.4.1

功能：
  - 监控系统宏观状态 s_t^meta = [Q̄_edge, Q_cloud, N_active, T̄_makespan]
  - 输出云卸载倾向系数 α_cloud ∈ [0,1] 和负载均衡触发信号 β_balance ∈ {0,1}
  - 规则辅助策略 (Rule-Assisted Policy) 安全约束
  - 慢时间尺度更新（每 T_meta_update 时隙）
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple, Optional


class MetaControllerNetwork(nn.Module):
    """
    Meta-Controller 神经网络
    
    结构: Linear(4,64) → LayerNorm → ReLU → Linear(64,32) → ReLU
    双头输出:
      - alpha_head: sigmoid → α_cloud ∈ [0,1]
      - beta_head: softmax → β_balance ∈ {0,1}
    """

    def __init__(self, meta_state_dim: int = 4, hidden_dim: int = 64):
        super(MetaControllerNetwork, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(meta_state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU()
        )
        # α_cloud ∈ [0,1] — 连续输出
        self.alpha_head = nn.Linear(hidden_dim // 2, 1)
        # β_balance ∈ {0,1} — 离散二值输出
        self.beta_head = nn.Linear(hidden_dim // 2, 2)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, meta_state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            meta_state: [B, 4] or [4]  系统宏观状态

        Returns:
            alpha_cloud: [B, 1] or [1]  云卸载倾向系数
            beta_logits: [B, 2] or [2]  负载均衡 logits
        """
        feat = self.encoder(meta_state)
        alpha_cloud = torch.sigmoid(self.alpha_head(feat))
        beta_logits = self.beta_head(feat)
        return alpha_cloud, beta_logits


class MetaController:
    """
    Meta-Controller 完整控制器（含规则辅助策略 + 独立 PPO 更新）

    使用:
        meta = MetaController(...)
        alpha, beta = meta.get_action(meta_state)  # 推理
        meta.store_transition(...)                  # 存经验
        meta.update()                               # 慢时间尺度训练
    """

    def __init__(self,
                 meta_state_dim: int = 4,
                 hidden_dim: int = 64,
                 lr: float = 5e-5,
                 gamma: float = 0.99,
                 clip_param: float = 0.2,
                 ppo_epochs: int = 5,
                 q_th_high: float = 0.8,
                 q_th_low: float = 0.3,
                 update_interval: int = 10,
                 device: torch.device = torch.device("cpu")):
        """
        Args:
            meta_state_dim: 宏观状态维度 (默认4)
            hidden_dim: MLP 隐藏层维度
            lr: 学习率 (L1 的 1/10)
            gamma: 折扣因子
            clip_param: PPO clip 参数
            ppo_epochs: PPO 训练轮数
            q_th_high: 高负载阈值 (触发强制云卸载)
            q_th_low: 低负载阈值 (限制云使用)
            update_interval: 更新间隔 (时隙数, 默认10)
            device: 计算设备
        """
        self.device = device
        self.q_th_high = q_th_high
        self.q_th_low = q_th_low
        self.update_interval = update_interval
        self.gamma = gamma
        self.clip_param = clip_param
        self.ppo_epochs = ppo_epochs

        # 网络
        self.network = MetaControllerNetwork(meta_state_dim, hidden_dim).to(device)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=lr, eps=1e-5)

        # 经验缓冲区
        self.buffer = MetaBuffer()

        # 当前输出 (缓存供 L1 agent 使用)
        self._current_alpha_cloud = 0.2  # 默认初始值
        self._current_beta_balance = 0
        self._step_counter = 0

    @property
    def alpha_cloud(self) -> float:
        """当前 α_cloud 值 (标量)"""
        return self._current_alpha_cloud

    @property
    def beta_balance(self) -> int:
        """当前 β_balance 值 (0 或 1)"""
        return self._current_beta_balance

    def get_action(self, meta_state: np.ndarray) -> Tuple[float, int]:
        """
        推理: 获取 α_cloud 和 β_balance

        Args:
            meta_state: [4] numpy 数组 [Q̄_edge, Q_cloud, N_active, T̄_makespan]

        Returns:
            alpha_cloud: float ∈ [0,1]
            beta_balance: int ∈ {0,1}
        """
        state_t = torch.FloatTensor(meta_state).unsqueeze(0).to(self.device)

        with torch.no_grad():
            alpha, beta_logits = self.network(state_t)

        alpha_val = alpha.item()
        beta_val = int(torch.argmax(F.softmax(beta_logits, dim=-1), dim=-1).item())

        # 规则辅助安全约束 (Rule-Assisted Policy)
        q_edge_mean = meta_state[0]  # 边缘平均队列长度 (归一化)
        alpha_val = self._apply_rule_constraints(alpha_val, q_edge_mean)

        self._current_alpha_cloud = alpha_val
        self._current_beta_balance = beta_val
        return alpha_val, beta_val

    def _apply_rule_constraints(self, alpha: float, q_edge_mean: float) -> float:
        """
        规则辅助策略 (§4.4.1) — 软约束版本
        - 边缘高负载 (q > q_th_high): 向高 α_cloud 方向软引导
        - 边缘低负载 (q < q_th_low): 向低 α_cloud 方向软引导
        - 中间负载: 不干预, 让神经网络自由决策
        """
        if q_edge_mean > self.q_th_high:
            # 高负载: 按超出比例将 alpha 向 0.7 方向插值
            overshoot = min((q_edge_mean - self.q_th_high) / (1.0 - self.q_th_high + 1e-8), 1.0)
            alpha = alpha + overshoot * (0.7 - alpha)
        elif q_edge_mean < self.q_th_low:
            # 低负载: 按低于阈值的比例将 alpha 向 0.15 方向软引导
            undershoot = min((self.q_th_low - q_edge_mean) / (self.q_th_low + 1e-8), 1.0)
            alpha = alpha - undershoot * (alpha - 0.15) * 0.5  # 乘 0.5 降低干预强度
        return float(np.clip(alpha, 0.05, 0.95))

    def should_update(self, step: int) -> bool:
        """检查是否到了慢时间尺度更新时机"""
        return step > 0 and step % self.update_interval == 0

    def store_transition(self, state: np.ndarray, alpha: float, beta: int,
                         reward: float, next_state: np.ndarray, done: bool):
        """存储经验到 Meta 缓冲区"""
        self.buffer.add(state, alpha, beta, reward, next_state, done)

    def update(self) -> Dict[str, float]:
        """
        PPO 更新 (慢时间尺度)

        Returns:
            训练信息字典
        """
        if len(self.buffer) < 2:
            return {}

        states, alphas, betas, rewards, next_states, dones = self.buffer.get_all()

        states_t = torch.FloatTensor(states).to(self.device)
        rewards_t = torch.FloatTensor(rewards).to(self.device)
        dones_t = torch.FloatTensor(dones).to(self.device)

        # 计算 returns (简单 MC)
        returns = []
        G = 0
        for r, d in zip(reversed(rewards), reversed(dones)):
            G = r + self.gamma * G * (1 - d)
            returns.insert(0, G)
        returns_t = torch.FloatTensor(returns).to(self.device)

        # 标准化 returns
        if len(returns_t) > 1:
            returns_t = (returns_t - returns_t.mean()) / (returns_t.std() + 1e-8)

        # 计算旧的 log_prob
        with torch.no_grad():
            old_alpha, old_beta_logits = self.network(states_t)
            old_beta_probs = F.softmax(old_beta_logits, dim=-1)
            betas_t = torch.LongTensor(betas).to(self.device)
            old_log_probs = torch.log(old_beta_probs.gather(1, betas_t.unsqueeze(1)) + 1e-8).squeeze(1)

        # PPO 训练
        total_loss = 0
        for _ in range(self.ppo_epochs):
            alpha_out, beta_logits_out = self.network(states_t)
            beta_probs = F.softmax(beta_logits_out, dim=-1)
            # 1. Beta (负载均衡) PPO Loss
            log_probs = torch.log(beta_probs.gather(1, betas_t.unsqueeze(1)) + 1e-8).squeeze(1)
            ratio = torch.exp(log_probs - old_log_probs.detach())
            surr1 = ratio * returns_t
            surr2 = torch.clamp(ratio, 1 - self.clip_param, 1 + self.clip_param) * returns_t
            policy_loss_beta = -torch.min(surr1, surr2).mean()

            # 2. Alpha (云倾向) Optimization Loss
            # 目标: 使 alpha_cloud 的输出方向与奖励 G 正相关
            # 这里使用简单的拟似策略梯度: alpha 增加时若奖励为正, 则 loss 降低
            policy_loss_alpha = -(alpha_out.squeeze() * returns_t).mean()

            # 3. 熵正则
            entropy = -(beta_probs * torch.log(beta_probs + 1e-8)).sum(dim=-1).mean()
            
            # 合并损失
            loss = policy_loss_beta + 0.5 * policy_loss_alpha - 0.01 * entropy

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.network.parameters(), 0.5)
            self.optimizer.step()
            total_loss += loss.item()

        self.buffer.clear()

        return {
            'meta_loss': total_loss / max(self.ppo_epochs, 1),
            'alpha_cloud': self._current_alpha_cloud,
            'beta_balance': self._current_beta_balance,
        }

    def build_meta_state(self, world) -> np.ndarray:
        """
        从 MecWorld 构建宏观状态向量

        s_t^meta = [Q̄_edge, Q_cloud, N_active, T̄_makespan]

        Args:
            world: MecWorld 实例

        Returns:
            meta_state: [4] numpy 数组 (归一化)
        """
        # 1. 边缘平均队列长度 (归一化到 [0,1])
        #    分母=5: 平均5个任务/服务器 → 满载; 合理反映10 agent + 4 server 场景
        edge_queue_lengths = []
        for s in world.servers:
            total_q = sum(len(q) for q in s.priority_server.priority_queues.values())
            edge_queue_lengths.append(total_q)
        q_edge_mean = np.mean(edge_queue_lengths) / 5.0 if edge_queue_lengths else 0.0  # 归一化

        # 2. 云队列长度 (归一化)
        #    分母=15: 与单云服务器容量匹配
        cloud_queue_total = 0
        for c in world.clouds:
            cloud_queue_total += sum(len(q) for q in c.priority_server.priority_queues.values())
        q_cloud = cloud_queue_total / 15.0
        if getattr(world, '_fix_cloud_load_obs', False) and world.clouds:
            # legacy priority_queues are never used by CloudServer (batch scheduler) -> always 0
            q_cloud = float(np.mean([c.load_index() for c in world.clouds]))  # 归一化

        # 3. 活跃机器人数量 (归一化)
        n_active = len(world.agents) / 30.0  # 归一化 (最大30)

        # 4. 最近时间窗口平均 makespan (归一化)
        recent_makespans = []
        for agent in world.agents:
            if agent.last_utility is not None:
                t_cur = float(agent.state.time_cur) if agent.state.time_cur else 0.0
                recent_makespans.append(t_cur)
        t_makespan_mean = np.mean(recent_makespans) / 2.0 if recent_makespans else 0.0  # 归一化

        return np.array([
            float(np.clip(q_edge_mean, 0, 1)),
            float(np.clip(q_cloud, 0, 1)),
            float(np.clip(n_active, 0, 1)),
            float(np.clip(t_makespan_mean, 0, 1)),
        ], dtype=np.float32)

    def reset(self):
        """重置 Meta-Controller 状态"""
        self._current_alpha_cloud = 0.2
        self._current_beta_balance = 0
        self._step_counter = 0
        self.buffer.clear()


class MetaBuffer:
    """Meta-Controller 经验缓冲区"""

    def __init__(self, max_size: int = 1000):
        self.max_size = max_size
        self.states = []
        self.alphas = []
        self.betas = []
        self.rewards = []
        self.next_states = []
        self.dones = []

    def add(self, state, alpha, beta, reward, next_state, done):
        self.states.append(state.copy())
        self.alphas.append(alpha)
        self.betas.append(beta)
        self.rewards.append(reward)
        self.next_states.append(next_state.copy())
        self.dones.append(float(done))

        if len(self.states) > self.max_size:
            self.states.pop(0)
            self.alphas.pop(0)
            self.betas.pop(0)
            self.rewards.pop(0)
            self.next_states.pop(0)
            self.dones.pop(0)

    def get_all(self):
        return (
            np.array(self.states),
            np.array(self.alphas),
            np.array(self.betas),
            np.array(self.rewards),
            np.array(self.next_states),
            np.array(self.dones),
        )

    def __len__(self):
        return len(self.states)

    def clear(self):
        self.states.clear()
        self.alphas.clear()
        self.betas.clear()
        self.rewards.clear()
        self.next_states.clear()
        self.dones.clear()
