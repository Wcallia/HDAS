# H-DAS 训练信号链路全面审计与数学复算报告 (TRAINING_SIGNAL_AUDIT)

- **报告时间**：2026-11-17 (Asia/Shanghai)
- **代码提交基线**：`c9bc01b72642b6a4eb0dd81f2fb2370969274011` / 分支 `exp/p16-balanced-scenarios-20261117`
- **定位**：对训练信号（“奖励各分量 → return/GAE → 优势归一化 → PPO actor 损失”）的底层数学机制与代码实现进行逐环节审计，给出不可篡改的数值复算证据。
- **纪律红线**：
  * P14（20001–20020）与 P15（22001–22020）的历史开发门槛判定保持 **FAIL**；
  * 盲测测试集（21001–21020 与 23001–23020）保持物理完全封存；
  * 论文稿件与返修正文保持暂停修改。

---

## 1. 对照历史 WSR 奖励验收记录 (`WSR_REWARD_ACCEPT.md`) 的适用性核查

对照此前在代码提交 `b8f7cf0` 验收的 `data/revision_runs_20261024/fairness_protocol/wsr_reward_accept/WSR_REWARD_ACCEPT.md` 与当前训练代码，逐项核验结论状态、代码位置与版本依据：

| 验收项目 | 历史验收结论 (`b8f7cf0`) | 当前代码实现与适用性分析 | 代码位置与版本依据 | 结论状态 |
| :--- | :--- | :--- | :--- | :---: |
| **1. WSR 诊断奖励恒等式** | 未折扣团队总回报 $R_{\text{team}} = \text{successes}/N$，误差为 0；$N = \text{admitted}$（在冻结回放下亦等于 arrived），不随算法改变，不存在拒接抬高 WSR 的可能。 | 当开启 `--c0_r1_wsr_reward True` 时，每个按期成功的工作流仅发放一次 $1/N$ 的团队标量奖励（广播给所有 agent，但不乘以智能体数），未成功记 0。全程 bypass 辅助奖励（`r_task=0`, `r_system=0`）。未折扣团队回报在浮点精度内（相对误差 $\le 2.22\times 10^{-16}$）恒等于逐回合官方 WSR/100。 | `onpolicy/envs/my/c0_r1_protocol.py:124-193`<br/>`onpolicy/envs/my/scenarios/simple_spread.py:276-289`<br/>*(依据: `de8cef3`, `73da40e`)* | **完全适用** |
| **2. 第 200 时隙语义（终止与截断）** | 旧训练在第 200 步硬截断且清空环境（无 drain），$V(s_T)$ 的 bootstrap 被置零（`masks=0`），导致 200 步后完成的工作流奖励无法进入训练 buffer。 | 当前 C0-R1 协议已全面重构：到达 200 步后仅停止新工作流到达，环境持续 drain 至所有已接纳工作流终结（true terminal）；以 `chunk=200` 步为单位切分，在非终态的 chunk 边界处 `masks[-1]=1.0`，调用 $V(s_T)$ 正常执行 GAE bootstrap，仅在 true terminal 时 `masks[-1]=0.0` 置零。旧缺陷已彻底修复。 | `onpolicy/runner/separated/my_runner.py:321-456`<br/>`onpolicy/envs/my/c0_r1_protocol.py:28-56, 196-216`<br/>`onpolicy/utils/separated_buffer.py:180-214`<br/>*(依据: `de8cef3`)* | **已演进修复** |
| **3. 云动作物理可用性** | 物理层云可用性 $\approx 100\%$；DAG 硬掩码仅排除约 1.2%~1.4% 决策；策略不选云源于策略输出分布而非物理掩码阻断。 | 物理连接、信道增益与回程排队模型未改动。DAG 掩码仅在子任务前驱未完成或链路断开时进行硬阻断，云动作在绝大部分时刻均物理可选。 | `onpolicy/envs/my/core.py:984-995, 1020-1030, 1175-1210`<br/>*(依据: `b8f7cf0` 延续至今)* | **完全适用** |
| **4. 策略云 Softmax 质量** | 历史日志未持久化全量 logits，无法事后重算云概率质量。 | 现有离散评估日志仍仅持久化采样后的离散动作索引，离线无法反推策略在全部候选服务器上的全量 softmax 分布。 | `tools/revision_experiment.py`<br/>`onpolicy/scripts/results/` | **完全适用** |

---

## 2. 训练信号全链路核对（“奖励各分量 → return/GAE → 优势归一化 → PPO actor 损失”）

```mermaid
flowchart TD
    A["环境步奖励计算<br/>(WSR 团队标量 1/N，广播给各 agent)"] -->|slot 0~199 延期暂存<br/>slot 200 集中 Flush 释放| B["步奖励 r_t 注入 Experience Buffer"]
    B --> C["Bellman 误差与 GAE 递推<br/>delta_t = r_t + gamma * denorm(V_t+1) * M_t+1 - denorm(V_t)<br/>A_hat_t = delta_t + gamma * lambda * M_t+1 * A_hat_t+1"]
    C -->|Chunk 边界非终态: M_200=1.0 启用 V_200 Bootstrap<br/>True Terminal: M_terminal=0.0 截断| D["未归一化优势 A_hat 与 Return R_t"]
    D --> E["单智能体局部白化归一化<br/>A_norm_t = (A_hat_t - mu_active) / (sigma_active + 1e-5)"]
    E --> F["PPO Actor 目标计算<br/>重要性采样比 r_t(theta) * A_norm_t 与 Clip 截断"]
    F -->|结合 EFT-KL 约束与决策掩码| G["总 Actor 损失<br/>L_actor = L_clip - c_ent * H + beta * D_KL"]
    G --> H["策略梯度反向传播<br/>归约分母: denom = actor_masks_batch.sum()"]
```

### 2.1 逐环节数学定义、参数配置与代码实现

1. **奖励各分量与延期释放机制**：
   - **代码位置**：`onpolicy/envs/my/c0_r1_protocol.py:124-193`
   - **参数**：`--c0_r1_wsr_reward True`, `gamma=1.0`
   - **机制**：
     * 辅助项被完全清零（`r_task=0.0`, `r_system=0.0`），只有工作流按期成功时发放 $1/N$；
     * **锁定前奖励延期发放（Credit Deferral）**：在到达期（slot 0~199），由于总接纳数 $N$ 尚未冻结锁定，所有按期成功的奖励被放入 `pending_success`，当步返回奖励严格为 `0.0`；
     * **第 200 步集中释放（Flush）**：在 slot 200，$N$ 终结锁定，此前累积的全部成功奖励在这一步瞬间释放：$r_{199} = \frac{\text{pending\_successes}}{N}$。slot 200 之后的工作流成功则当步实时发放 $1/N$。
2. **Return 与 GAE 计算及 Bootstrap**：
   - **代码位置**：`onpolicy/runner/separated/base_runner.py:130-143`, `onpolicy/utils/separated_buffer.py:198-214`
   - **参数**：`gamma = 1.0`, `gae_lambda = 0.95`, `use_valuenorm = True`
   - **递推公式**：
     $$\delta_t = r_t + \gamma \cdot \text{denorm}(V(s_{t+1})) \cdot M_{t+1} - \text{denorm}(V(s_t))$$
     $$\hat{A}_t = \delta_t + \gamma \lambda M_{t+1} \hat{A}_{t+1}$$
     $$R_t = \hat{A}_t + \text{denorm}(V(s_t))$$
   - **终止与截断处理**：
     * 非终态 Chunk 边界（$t=199$ 且环境仍在 drain）：$M_{200} = 1.0$，调用 Critic 网络前向计算 $V(s_{200})$ 进行标准的跨 chunk bootstrap；
     * 真实终态（True Terminal）：$M_{t+1} = 0.0$，截断 bootstrap，吸收态价值置零。
3. **优势单智能体局部白化（Local Whitening）**：
   - **代码位置**：`onpolicy/algorithms/r_mappo/r_mappo.py:311-320`
   - **计算公式**：
     $$\mu = \frac{1}{|\mathcal{M}_{\text{active}}|} \sum_{t \in \mathcal{M}_{\text{active}}} \hat{A}_t, \quad \sigma = \sqrt{\frac{1}{|\mathcal{M}_{\text{active}}|} \sum_{t \in \mathcal{M}_{\text{active}}} (\hat{A}_t - \mu)^2}$$
     $$\tilde{A}_t = \frac{\hat{A}_t - \mu}{\sigma + 10^{-5}}$$
   - **特点**：单智能体单 chunk（200 步）局部归一化，不跨智能体共享 mean/std，仅在有效动作步（`active_masks == 1.0`）上计算统计量。
4. **场景权重处理**：
   - **代码位置**：`onpolicy/envs/my/train_scenario_mix.py:15-60`
   - **机制**：采用动态等概率场景生成流（`C0`, `slack3`, `ratio20`, `stress` 各占 25%），无显式人工加权损失系数，四场景在样本分布上等权混合。
5. **DAG 子任务与背景作业决策的处理**：
   - **代码位置**：`onpolicy/envs/my/core.py:996-1008, 1330-1360`，`onpolicy/envs/my/execution_lifecycle.py:73-87`，`onpolicy/algorithms/r_mappo/r_mappo.py:134-138, 185-192`
   - **处理差异**：
     * **DAG 子任务**：拓扑工作流中就绪的子任务分配给空闲 agent，`decision_masks = 1.0`，直接决定 WSR；
     * **背景作业**：无就绪子任务时空闲 agent 处理本地作业，真实抢占边缘队列与通信资源，但 `decision_masks = 0.0`；
     * **关键偏差**：在 P14/P15 当前设置中，`p1_actor_decision_mask = False`，背景作业被分配 `active_masks = 1.0`，与 DAG 子任务一并参与 PPO actor 策略损失计算和 EFT-KL 约束更新；损失归约分母 `denom = actor_masks_batch.sum()` 将两者混为一谈。

---

## 3. 训练样本复算与证据

### 3.1 数据缺口记录与最小冻结采集计划
- **现有数据缺口**：
  官方训练日志 `runs_p15/seed1..4/training.jsonl` 仅保存每次 PPO 更新的宏观聚合统计值（4 种子 $\times$ 40 次更新 = 160 条更新记录，1600 个 agent-update），但未持久化逐步（step-by-step）原始 transition（逐步 $r_t$、$V(s_t)$、步级 $\hat{A}_t$）。
- **最小冻结采集计划**：
  * **环境生成器种子**：使用已冻结的独立训练生成器种子 `generator_seed = 25931`，**严格不使用开发集（20001–20020, 22001–22020）或盲测集（21001–21020, 23001–23020）**；
  * **模型副本**：加载 P15 种子 1 官方 8k 检查点副本，校验 SHA256 为 `eade1b4d4b916257b16f8b2617c1753b9c80f7ca166c18ae5a282d4c762617fe`；
  * **采集规模**：恰好采集 1 个完整 chunk（200 slots），`torch.no_grad()`，**严格不执行 `optimizer.step()`，不更新任何网络参数**；
  * **记录完整字段**：保存逐步 `rewards`, `masks`, `value_preds`, `actions`, `action_log_probs`, `active_masks`, `decision_masks`。

### 3.2 宏观训练指标复算（1600 个 Agent-Update）
基于 4 种子全量训练日志精确复算，全局统计特征如下（详见证据文件 [`training_signal_audit_evidence.json`](file:///e:/project/504.74/HDAS_20261021/HDAS_20261021/code/c0_r1_p0_20261103/docs/p15_eft_kl/training_signal_audit_evidence.json)）：

| 训练指标项 | 全局均值 | 全局标准差 | 最小值 | 中位数 (P50) | 最大值 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **策略损失 `policy_loss`** | -0.00627 | 0.00482 | -0.03448 | -0.00529 | +0.00606 |
| **价值损失 `value_loss`** | 0.33159 | 0.33231 | 0.00026 | 0.21706 | 1.82107 |
| **动作熵 `dist_entropy`** | 0.42687 | 0.13948 | 0.00776 | 0.41996 | 0.78550 |
| **先验散度 `eft_kl`** | 0.06092 | 0.06804 | 0.00050 | 0.03759 | 0.62440 |
| **未归一化优势均值 `raw_adv_mean`** | 0.01951 | 0.04134 | -0.07531 | 0.01442 | 0.11788 |
| **未归一化优势标准差 `raw_adv_std`** | 0.10730 | 0.05384 | 0.00123 | 0.10720 | 0.22263 |
| **归一化优势均值 `adv_mean`** | $5.80\times 10^{-10}$ | $2.25\times 10^{-8}$ | $-8.86\times 10^{-8}$ | $1.11\times 10^{-9}$ | $9.24\times 10^{-8}$ |
| **归一化优势标准差 `adv_std`** | 0.99982 | 0.00045 | 0.99191 | 0.99991 | 0.99996 |
| **Actor 梯度范数** | 0.20177 | 0.10028 | 0.00971 | 0.19105 | 0.73727 |
| **Critic 梯度范数** | 1.17587 | 1.03172 | 0.05539 | 0.89819 | 7.96124 |
| **裁剪比例 `clip_fraction`** | 0.05957 | 0.04970 | 0.00000 | 0.04617 | 0.29300 |

### 3.3 微观单步独立复算对比与数值验证（200 步真实 Transition）
使用纯 NumPy/Python 独立重写 Bellman 递推、GAE 递推与局部白化归一化函数，将独立复算值与框架底层输出进行逐项对齐验证：

1. **Return 复算最大绝对误差**：
   $$\max_{t} |R_{\text{independent}, t} - R_{\text{framework}, t}| = \mathbf{0.00 \times 10^0} \quad (\text{完全精确一致})$$
2. **归一化优势复算最大绝对误差**：
   $$\max_{t} |\tilde{A}_{\text{independent}, t} - \tilde{A}_{\text{framework}, t}| = \mathbf{2.38 \times 10^{-7}} \quad (\text{单精度浮点极限内闭合})$$
3. **奖励延期释放证据**：
   在补采的 200 步中，前 199 步奖励全部为 `0.0`；在第 200 步（索引 199）集中释放：$r_{199} = 0.57142857$（即 $4/7$），实证证实了“到达期暂存、第 200 步集中释放”的物理现象。

---

## 4. 一致项、明确实现偏差与证据缺失的严格界定

### 4.1 已核验一致项
1. **WSR 目标一致性**：未折扣团队总回报 $R_{\text{team}} = \text{successes}/N$，无虚假奖励注入，目标与官方 WSR 严格对齐；
2. **场景抽样均衡性**：四场景等概率抽取（各约 25%），状态转移与动作物理空间符合环境设定；
3. **物理可用性保真**：云动作几乎 100% 物理可选；背景作业真实占用边缘服务器计算资源与无线通信信道；
4. **GAE Bootstrap 正确性**：在 continuous drain 框架下，跨 chunk 边界在非终态时正常进行 $V(s_T)$ bootstrap，true terminal 时安全截断。

### 4.2 明确实现偏差与数值机制（非目标错误，而是机制特性）
1. **信贷分配迟滞（Credit Assignment Lag）**：
   - **数值机制**：前 199 步无论子任务放置质量如何，步奖励均为 0；所有奖励在 slot 200 突发释放。经过单 agent 局部白化后，slot 200 处的优势跃升至正向极值，主导了 PPO 的重要性裁剪损失，而真正决定拓扑调度成败的早期先序子任务卸载决策获得的梯度信号信噪比被压缩。
   - **严谨界定**：这是延迟支付结构的固有数值结果，解释了时间轴上的梯度方差分布，但**不能单方面认定为跨场景分化的充要原因**。
2. **背景作业参与策略更新与“背景梯度稀释”（待验证假设）**：
   - **数值机制**：背景作业占全部决策步的约 **$30.7\%$**（在补采样本中甚至更高）。由于 `p1_actor_decision_mask = False`，背景作业被分配 `active_masks = 1.0`，计入 PPO actor loss 与 EFT-KL 损失的归约分母 `denom`。智能体在大量背景作业决策上被动拟合 EFT 先验，消耗了约 1/3 的策略更新容量；而 WSR 纯粹取决于 DAG 工作流。
   - **严谨界定（待验证假设）**：背景作业并非无效数据，而是系统背景负载（具有物理意义）。关于将其与 DAG 决策等权反向传播是否构成“背景梯度稀释”并实质损害 DAG 决策策略，当前仅为机制分析提出的**待验证假设**，尚缺乏消融实验支持，不能作为定论。

### 4.3 证据缺失项
1. 离线评估回放未持久化 actor 在各时间步的全量 softmax 分布，因而无法事后重构策略对云节点的真实概率质量演化；
2. 现有训练日志未保存全生命周期的原始 transition 序列，使得精细化时序分析必须依赖离散快照补采。

---

## 5. 基于核对结果提出的未来单因素候选方案（注：本轮 P16 不纳入）

> [!IMPORTANT]
> **纪律声明**：本节讨论的 decision mask（`--p1_actor_decision_mask True`）提案**不纳入本轮 P16 实验**。本轮 P16 严格以预注册 `73da40e` 的四场景分层均衡采样为唯一变更项。本节仅作为审计延伸记录，留待后续轮次经独立预注册后审议。

遵从**不随意修改奖励、不调整 $\beta$、不破坏物理环境真实性**的原则，基于决策类型分布分析，记录未来可检验的单因素方案提案：

- **单因素控制点**：开启 **`--p1_actor_decision_mask True`**（策略梯度反向传播仅聚焦于 DAG 首次放置决策，背景作业保持物理运行）。
- **对照组**：保持 `--p1_actor_decision_mask False`（P15 当前设置）。
- **核心机制假设**：
  保持环境物理仿真 100% 真实保真（背景作业依然在每步真实生成、真实抢占边缘队列和通信带宽，绝不修改物理 MDP）；但将 PPO actor 的策略梯度与 EFT-KL 损失归约严格限制在直接决定 WSR 成败的 DAG 工作流决策上，屏蔽背景作业样本对策略更新的潜在稀释。
- **检验方案与门槛**：
  * 使用相同的四场景混合训练与 22001–22020 冻结测试集；
  * 门禁 1（恒等性）：未折扣团队奖励与 WSR 恒等式依然严格成立；
  * 门禁 2（梯度聚焦）：actor 更新完全聚焦于关键 DAG 调度决策；
  * 门禁 3（跨种子一致性）：在 4 种子评估中，四场景等权 WSR 均值实现跨种子一致正收益（注：历史记录中 P15 的“三正一负”是相对 P14 而言；P15 相对 EFT 规则基线实际上只有 1 个种子胜出、3 个种子落后；未来目标为 4 种子全正且均值超越 EFT 规则基线）。
- **训练预算**：沿用标准预算 4 种子 $\times$ 8000 步（总计 32000 steps），不扩充训练步数。

---

## 6. 止步规则与执行状态

- **封存状态**：21001–21020 与 23001–23020 保持未生成、未打开的完全封存状态；
- **训练与论文**：本轮不启动新训练，新一轮训练必须在独立完成预注册后方可开启；论文稿件返修继续暂缓；
- **交付内容**：已完成 WSR 历史验收适用性核对、训练信号全链路核查、宏微观独立复算与误差闭环、偏差机制界定及单因素方案设计。
