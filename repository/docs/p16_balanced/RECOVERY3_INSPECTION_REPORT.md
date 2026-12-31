# P16 第三次技术恢复现场核验与诊断报告 (RECOVERY3_INSPECTION_REPORT)

- **执行时间**：2026-11-18 (Asia/Shanghai)
- **预注册基线**：`73da40e468d2079955ff978107b2792cb37dfa07`
- **核验工具**：[`verify_5_candidates.py`](file:///E:/project/504.74/HDAS_20261021/HDAS_20261021/code/c0_r1_p0_20261103/docs/p16_balanced/recovery/verify_5_candidates.py)
- **数据依据**：[`candidate_verification_report.json`](file:///E:/project/504.74/HDAS_20261021/HDAS_20261021/code/c0_r1_p0_20261103/docs/p16_balanced/recovery/candidate_verification_report.json) 与 [`b3_inspection_report.json`](file:///E:/project/504.74/HDAS_20261021/HDAS_20261021/code/c0_r1_p0_20261103/docs/p16_balanced/recovery/b3_inspection_report.json)

---

## 1. 五个已完成候选 (A1, B1, A2, B2, A3) 核验结论

依据用户授权与预注册协议，对已完成的五个 8000 slots 检查点执行 100% 全要素核验：

| 候选名称 | 种子 | 训练输出路径 | 证据目录 | 8k 检查点 | 权重 SHA256 (31个) | ValueNorm (10智能体) | 槽位序列 (1..8000) | 场景暴露均衡 | 核验结论 |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A_s1** | 1 | `train/A_s1` | `actual/train/A_s1` | 8000 | 100% 匹配 | 全部有限且有效 | 无间隙无重复 | 4场景各2000 | **PASS (复用)** |
| **B_s1** | 1 | `train/B_s1_restart2` | `actual_restart2/train/B_s1` | 8000 | 100% 匹配 | 全部有限且有效 | 无间隙无重复 | 4场景各2000 | **PASS (复用)** |
| **A_s2** | 2 | `train/A_s2` | `actual_restart2/train/A_s2` | 8000 | 100% 匹配 | 全部有限且有效 | 无间隙无重复 | 4场景各2000 | **PASS (复用)** |
| **B_s2** | 2 | `train/B_s2` | `actual_restart2/train/B_s2` | 8000 | 100% 匹配 | 全部有限且有效 | 无间隙无重复 | 4场景各2000 | **PASS (复用)** |
| **A_s3** | 3 | `train/A_s3` | `actual_restart2/train/A_s3` | 8000 | 100% 匹配 | 全部有限且有效 | 无间隙无重复 | 4场景各2000 | **PASS (复用)** |

**核验细节要点**：
1. **模型与 ValueNorm**：每个检查点包含完整的 10 个 actor、10 个 critic、10 个 vnrom 及 1 个 meta_controller；全部智能体的 `running_mean`、`running_mean_sq` 均为有限实数，`debiasing_term > 0`。
2. **配置一致性**：B 臂与同种子 A 臂配置仅存在严格受控的单一参数差异 `train_scenario_balanced: [False, True]`，未引入任何其他超参数漂移。
3. **初始状态严格同构**：每个种子的 A/B 两臂初始化网络参数 digest 与 `accept/result.json` 中的 `initial_states` 完全吻合。

---

## 2. B3 现场状态深度诊断与处置决策

对第二次恢复中断现场 `train/B_s3` 及 `actual_restart2/train/B_s3` 进行全维度技术核查：

1. **时隙与耗时现场**：
   - `training.jsonl` 最终记录第 37 回合（7600 时隙），单作业耗时已达 965.0 秒；
   - 因单作业 1000 秒硬上限到达（`SEED_CAP = 1000.0s`），进程在 7600 至 8000 时隙之间被看守强杀终止（`TimeoutError: job hard limit train_B_s3`）。
2. **检查点与权重完整性核查**：
   - 检查点目录仅发现 `checkpoint_slots_2000`、`checkpoint_slots_4000`、`checkpoint_slots_6000`；
   - **在 7600 时隙处完全无任何检查点文件**（仅保存日志条目）；
   - 在 6000 时隙检查点中，仅包含 actor、critic、valuenorm 与 meta_controller 静态网络参数。
3. **关键训练动态状态缺失项**：
   - ❌ **优化器状态 (Optimizer State)**：完全缺失 Adam 动量缓存（momentum）、二阶平方梯度矩估计与学习率步数；
   - ❌ **随机数生成器状态 (RNG States)**：完全缺失 PyTorch (CPU/CUDA)、NumPy 及 Python random 状态向量；
   - ❌ **场景抽样器状态 (Scenario Mix State)**：完全缺失四场景均衡抽样器内部排列队列与 episode 指针；
   - ❌ **环境仿真世界状态 (Simulation World State)**：完全缺失离散事件世界时钟、车载信道衰落状态、智能体移动位置及未完结 DAG 工作流状态；
   - ❌ **RNN 隐状态与未完成 Rollout 缓存**：完全缺失时隙边界连续 hidden states 及 PPO 经验缓存。
4. **决策判定**：
   - **严禁从 6000 slots 伪断点热启动**：缺失动态状态将导致策略更新剧烈震荡、破坏确定性随机数流，违反原预注册协议；
   - **处置动作**：完整保留 `train/B_s3` 旧文件与现场；在全新独立输出目录 `train/B_s3_restart3` 中，从原定种子 3 重新初始化并完整训练至 8000 slots。

---

## 3. 预算台账与时间结余

严格继承历次尝试计费，不自动延长预算：

- **预注册硬上限**：`8400.00 秒`
- **现场 1 (原运行)**：1170.00 秒
- **现场 2 (第一次恢复实测)**：150.90 秒
- **现场 3 (第二次恢复实测)**：4567.03 秒
- **历史累计计费**：`5887.93 秒`
- **本次第三次恢复可用预算**：`8400.00 - 5887.93 = 2512.07 秒`（约 41.87 分钟）
- **单作业硬上限**：`SEED_CAP = 1000.00 秒`
- **后续评估阶段预算**：`14400.00 秒`（独立计量，分秒未动）

---

## 4. 剩余训练与评估执行规约

1. **训练序列**：`B3 (seed 3)` $\to$ `A4 (seed 4)` $\to$ `B4 (seed 4)`；
2. **看守机制**：由独立 Windows Job Object 看守树实时守护，总训练时间到达 8400 秒或单作业到达 1000 秒立即落盘 `budget_stop`，不自动延长；
3. **评估推进**：八个 8k 检查点全部就绪后，一次性生成 `24001–24020` 输入，启动 64 个同输入并发评估（4 进程并行），全精度有理数检验门槛判定；
4. **盲测封存**：继续物理封存 `21001–21020` 与 `23001–23020`。
