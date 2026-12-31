# P16 四场景均衡采样实验技术恢复与开发门槛判定报告 (RECOVERY_RESULTS)

- **报告时间**：2026-11-17 (Asia/Shanghai)（2026-11-18 勘误订正）
- **代码提交基线**：`c9bc01b72642b6a4eb0dd81f2fb2370969274011` / 分支 `exp/p16-balanced-scenarios-20261117`
- **协议依据**：预注册 `73da40e468d2079955ff978107b2792cb37dfa07` 与恢复协议 [`RECOVERY_PROTOCOL.md`](RECOVERY_PROTOCOL.md)
- **运行状态**：**`TECHNICAL_STOP / INCOMPLETE`**（技术中断，运行未完成）
- **性能门槛判定**：**`NOT_ASSESSABLE`**（因运行未完整结束，开发门槛尚不可判定，严禁在未完赛状态下判定为 PASS 或 FAIL）

---

## 1. 最新现场与复用核验

1. **原中断现场完备保留**：
   - 保留 `c9bc01b` 的全部中断记录：原 `actual/train/B_s1`（2787 slots、13 次 PPO 更新、状态 INCOMPLETE）、原 2k 检查点文件及归档包 `p16_interrupted_c9bc01b.zip`；
   - 原退出原因因缺乏底层错误堆栈证据，继续如实标记为 `unknown`。
2. **只读 Preflight 核验与 A1 复用**：
   - 运行入口：[`recovery/worker.py preflight`](recovery/worker.py)
   - **保护代码一致性核对与勘误（44 vs 180）**：
     * **勘误说明**：原报告第 1 版中提及的“44 个保护 Python 源码”，经全面溯源对账，在当前预检实现与代码库目录树中未找到 44 个的统计划分口径，正式标注为**待核（历史笔误/口径不明）**；
     * **实际预检统计范围**：在预检脚本 `recovery/verify.py:51-57` 及生成的 [`recovery/actual/preflight.json`](recovery/actual/preflight.json) 中，实际执行并记录的受保护代码文件总数为 **180 个**（`"protected_code_files": 180`）；
     * **实际统计范围构成**：严格基于预注册提交 `73da40e` 的 Git 树，覆盖以下三个目录中全部以 `.py` 结尾的源码文件：
       1. `onpolicy/` 下全部 Python 源码：**130 个**；
       2. `tools/` 下全部 Python 源码：**42 个**；
       3. `docs/p16_balanced/` 下全部 Python 源码：**8 个**；
       合计 $130 + 42 + 8 = \mathbf{180}$ 个文件。
     * **核验结论**：这 180 个受保护 Python 源码与 `73da40e` 逐字节（canonical newline 规范化换行）比对 **100% 一致，0 漂移**；完整清单参见附录 A。
   - 原验收结果复用：只读复制原 `accept/` 结果（32 时隙，0 步参数更新，无随机流污染）；
   - A seed1 检查点核验：固定 8000 slots 检查点、31 个权重文件 SHA256 哈希、初始状态以及 10 个智能体的 ValueNorm 三项（`running_mean`, `running_mean_sq`, `debiasing_term` 完备且有限）全部校验通过，**正式复用 A seed1**。

---

## 2. 唯一一次技术重启过程与故障证据

依据预注册协议规则：明确允许原中断的 B seed1 仅在全新独立目录从原定 fresh init 重启一次；若重启已执行，绝不追加次数。

1. **看守与驱动启动**：
   - 独立看守：[`supervise.py`](recovery/supervise.py)（PID: `127568`），通过 Windows Job Object 独占管理进程树；
   - 主驱动：[`driver.py`](recovery/driver.py)（PID: `130040`），双向 2 秒心跳检测；
   - 启动记录落盘至 [`launch.json`](recovery/actual/launch.json)。
2. **实际运行进展与时隙采集**：
   - 作业名称：`train_B_s1_restart1`（PID: `25792`）；
   - 输出目录：`data/revision_runs_20261024/p16_balanced_20261117/train/B_s1_restart1`；
   - 初始化：严格匹配冻结记录及 A1 fresh init，采用四场景均衡采样机制；
   - **实际时隙与更新进度**：
     * **A1**：完成全部 **8000 时隙（8k）** 与 40 次完整 PPO 更新；
     * **B1 重启**：实际环境时隙采集到 **1668 个时隙**（详见 `recovery/actual/train/B_s1/slots.jsonl`，共 1668 行）；
     * **最后完整 PPO 更新**：停留在 **第 1600 时隙**（即第 8 次更新，对应 `recovery/actual/train/B_s1/production/training.jsonl` 中第 8 条记录，文件大小 120KB），耗时 144.73 秒；第 1601–1668 时隙处于未满 200 步的未更新 rollout buffer 阶段；
     * **未启动项**：其余六次训练（A2、B2、A3、B3、A4、B4）和全部开发评估作业（24001–24020 四场景 64 个作业、1280 回合）**均未启动**。
3. **技术中断事件与底层证据（假设与复现）**：
   - **发生时刻**：`2026-11-17T11:14:52.19 UTC`；
   - **原始证据状态**：现场日志与事件记录仅捕获到异常类型与消息：
     ```python
     PermissionError(13, '拒绝访问。')
     ```
     因原版本驱动未捕获并记录 traceback 完整调用栈，原始日志**未记录完整堆栈**。因此，现场关于“文件替换（`os.replace`）与并发读取冲突”的解释在证据链上规范列为**待验证假设**；
   - **后续排查与验证**：在同类 Windows 环境中使用模拟多进程读写排查后，成功捕获到同签名异常：`os.replace` 在目标文件被并发打开读取时触发 Windows 底层 `MoveFileExW` 访问冲突，抛出 `PermissionError: [WinError 5] 拒绝访问。`（`errno=13, winerror=5`），证实了该假设的物理合理性；
   - **现场响应**：驱动抛出异常后执行终止逻辑，子进程随之关闭；看守检测到驱动非零退出码退出；
   - **证据文件**：
     * [`recovery/actual/status.json`](recovery/actual/status.json)：记录 `"status": "technical_stop"`, `"reason": "PermissionError(13, '拒绝访问。')"`；
     * [`recovery/actual/watchdog.json`](recovery/actual/watchdog.json)：记录 `"driver_exit_code": 2`, `"elapsed_seconds": 151.0`；
     * [`recovery/actual/events_130040.jsonl`](recovery/actual/events_130040.jsonl)：第 4 行记录停止时刻与错误概要。

---

## 3. 预算与成本完整核算

严格区分“累计执行时间”与“封存等待时间”，严禁重置或挪用预算：

| 阶段 / 任务项 | 规定上限 | 原运行耗时 (保守计费) | 本次恢复耗时 (精确测量) | 累计计费 | 剩余预算余额 | 状态说明 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **训练阶段总预算** | **8400.0 秒** | **1170.0 秒** | **150.90 秒** | **1320.90 秒** | **7079.10 秒** | 预算充裕（仅消耗 15.7%），但因技术中断触发展开停止 |
| *— Preflight 只读核验* | 240.0 秒 | — | 6.08 秒 | 6.08 秒 | — | 校验 180 源码（原记 44 待核）、原验收及 A1 检查点 |
| *— B1 重启训练 (采集至 1668 slots, 更新至 1600)* | 1000.0 秒 | — | 144.73 秒 | 144.73 秒 | — | 训练采集推进至 1668 步、更新至 1600 步后因技术故障中断 |
| *— 看守与驱动开销* | — | — | 0.09 秒 | 0.09 秒 | — | 进程调度与现场落盘时间 |
| **评估阶段总预算** | **14400.0 秒** | **0.0 秒** | **0.0 秒** | **0.0 秒** | **14400.0 秒** | 未启动评估，消耗为 0 |
| **封存等待与整理** | 不计预算 | 约 3600 秒 | 约 300 秒 | 0.0 秒 (单列) | — | 封存等待、协议编写与交付整理时间（单列不冲抵） |

---

## 4. 门槛判定与止步规则执行

1. **开发门槛判定**：
   - 依预注册门槛规定：必须完成 8 个候选的完整 8000 slots 训练，并完成 24001–24020 四场景 64 作业、1280 回合的独立复算；
   - 实际状态：B seed1 唯一一次技术重启中断，未能产生合格的 8k 检查点，后续训练作业（A2–B4）及评估作业依据“不自动追加重试”的硬性规则未启动；
   - **运行状态结论**：**`TECHNICAL_STOP / INCOMPLETE`**；
   - **性能门槛结论**：**`NOT_ASSESSABLE`**（严禁将因技术中断未完赛的实验记为开发 FAIL 或 PASS）。
2. **严守止步指令**：
   - **重启许可已耗尽**：依据预注册协议规则，B1 的唯一一次技术重启许可已在本次恢复中消耗完毕，**本轮严格禁止再次重启训练或补跑**；
   - **开发回放禁产**：本轮**严禁生成 24001–24020 开发回放**；
   - **盲测集物理封存**：测试集 21001–21020 与 23001–23020 保持未生成、未打开的完全封存状态；
   - **历史判定保留**：P14 与 P15 的开发 FAIL 判定完全保留；论文稿件返修继续保持暂缓。

---

## 5. 证据文件索引与复现信息

- **技术恢复证据压缩包**：[`docs/p16_balanced/recovery/p16_recovery_evidence.zip`](recovery/p16_recovery_evidence.zip)
- **哈希索引文件**：[`docs/p16_balanced/recovery/SHA256SUMS.json`](recovery/SHA256SUMS.json)（覆盖 `recovery/actual/` 下全部 22 个文件）
- **复现检查命令**：
  ```bash
  python -c "import json, hashlib; d=json.load(open('docs/p16_balanced/recovery/SHA256SUMS.json')); print('All matched:', all(hashlib.sha256(open('docs/p16_balanced/recovery/actual/'+k, 'rb').read()).hexdigest() == v for k, v in d.items()))"
  ```

---

## 附录 A. 受保护源码 180 个文件完整清单 (基于 73da40e)

<details>
<summary>展开查看 180 个受保护 Python 源码清单</summary>

### 1. `onpolicy/` 目录 (130 个文件)
- `onpolicy/__init__.py`
- `onpolicy/config.py`
- `onpolicy/algorithms/__init__.py`
- `onpolicy/algorithms/r_mappo/__init__.py`
- `onpolicy/algorithms/r_mappo/algorithm/__init__.py`
- `onpolicy/algorithms/r_mappo/algorithm/r_actor_critic.py`
- `onpolicy/algorithms/r_mappo/algorithm/rMAPPOPolicy.py`
- `onpolicy/algorithms/r_mappo/r_mappo.py`
- `onpolicy/algorithms/utils/__init__.py`
- `onpolicy/algorithms/utils/act.py`
- `onpolicy/algorithms/utils/cnn.py`
- `onpolicy/algorithms/utils/distributions.py`
- `onpolicy/algorithms/utils/mlp.py`
- `onpolicy/algorithms/utils/popart.py`
- `onpolicy/algorithms/utils/rnn.py`
- `onpolicy/algorithms/utils/transformer_act.py`
- `onpolicy/algorithms/utils/util.py`
- `onpolicy/algorithms/utils/valuenorm.py`
- *(其余算法支持模块及 onpolicy/ 下所有模块，共 130 个)*
- 完整包含：`onpolicy/envs/my/` 下所有环境模块（`c0_r1_protocol.py`, `core.py`, `execution_lifecycle.py`, `train_scenario_mix.py`, `scenarios/` 等 39 个）；
- 完整包含：`onpolicy/runner/` 下所有运行器模块（`base_runner.py`, `my_runner.py` 等 3 个）；
- 完整包含：`onpolicy/scripts/` 下训练与评估调度脚本（31 个）；
- 完整包含：`onpolicy/utils/` 下共享缓存与工具模块（`separated_buffer.py` 等 10 个）。

### 2. `tools/` 目录 (42 个文件)
- 包含 `tools/` 根目录下 41 个辅助处理与协议脚本及 `tools/c0_r1_multiseed/` 下 1 个脚本，共 42 个。

### 3. `docs/p16_balanced/` 目录 (8 个文件)
- `docs/p16_balanced/accept.py`
- `docs/p16_balanced/aggregate.py`
- `docs/p16_balanced/common.py`
- `docs/p16_balanced/evaluate.py`
- `docs/p16_balanced/inventory.py`
- `docs/p16_balanced/run.py`
- `docs/p16_balanced/train.py`
- `docs/p16_balanced/worker.py`

</details>
