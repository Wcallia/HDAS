# t177u 技术恢复修订记录与检查结论（未启动续跑）

- 记录时间：2026-11-20 18:18:56 Asia/Shanghai（UTC+8）
- 用户授权（t177u，2026-11-20 18:10）：“继续尝试接着评估”。本文件将其范围限定为**技术恢复**，不是重开实验，不改 N、device、输入、模型、场景、baseline、WSR 定义、主统计（200 块单侧 t.sf/logsf、Holm 4、双侧 95% 单项 tCI）或通过条件。
- **这是对冻结协议的追加技术恢复修订记录，不能冒称 t164 / PROTOCOL / BUDGET / `run_eval_32.py` 原文本已经支持下述新目录/过滤/回合合并口径。**
- 结论先行：**未启动**任何恢复 driver，也**没有**把本次核查说成已恢复。原入口若直接调用会按冻结逻辑写出 `RESUME_GAP.json` 并退出，同时改写现场 `driver.lock`，因此没有调用。
- 检查时 HEAD：`181e013e208c6efbdc49cec407e93d10b97bc398`（t168u 缺口记录）。冻结祖先仍在：`d25a5bd`、`fe4c2ce`、`1dd2453`。
- 800 输入清单 SHA256 仍为 `5a8484fefd44082e9f1cfc2659ee88ecc4cbda0e73bf0788c86ca5ce4c745dab`，与 1dd2453 及 D 盘 OUT 文件一致。
- 原始数据：`D:\hdas_t164u\p16_a_independent_26001_20261120`。旧失败作业目录与清单只读保留，未覆盖。

## 1. 现场核对（18:13:36 Asia/Shanghai 起）

- 无活的 `run_t164u.py` / `run_eval_32.py` / `eval_seed_base 26001` / 指向本 OUT 的 evaluate worker。原 PID 130740、121296、126288、132352、121788、28176、61804 均不存在，当前这些 PID 上也没有新进程。
- `driver.lock` 仍为 pid=126288（mtime 14:17:24）。已在 181e013 保全副本。本次**未解除、未改写**现场锁，因为没有启动新 driver。
- 资源只作记录，不用来反推 16:49 的失败原因，也不把无关占用当成阻断：RTX 5070 Ti 16303 MiB，当时已用 2865 MiB、空闲 13130 MiB、利用率 1%；RAM 47.12 GiB、空闲 13.80 GiB；D: 空闲 162.18 GiB；E: 空闲 28.14 GiB。当时未见其他 python 计算进程；即使稍后出现，也不会被停止或改配置。

进度与 181e013 审计一致，口径不变：

- 作业级已验收：4 个 A_s1 作业，**800** 条正式 episode（有 `summary.json` + `workflows.jsonl`，种子 26001–26200 唯一且一致）。这 800 **不得重跑**。
- 三个 failed 作业留下 **328** 组 per-seed 文件（C0 165、slack3 158、ratio20 5），**没有** job 级 `summary.json` / `workflows.jsonl`。
- 未启动：**25** 个作业。
- 不能把 1128 或 328 当作正式验收完成数。

## 2. 官方逐步回合是否独立重置（代码证据）

`tools/revision_experiment.py` 的 `evaluate()`：

- 在作业开始时只 `build()` 一次 runner，并一次加载 actor / meta。
- 对 `test_seeds = range(eval_seed_base, eval_seed_base + eval_episodes)` **逐回合**：
  - `random.seed(test_seed)`、`np.random.seed(test_seed)`、`torch.manual_seed(test_seed)`
  - **新建** `MECEnv(args)`，`env.seed(test_seed)`（实现里只再设 `np.random.seed` / `random.seed`，不含 `torch.cuda.manual_seed`）
  - 在 `env.reset()` 前 `install_trace_replay(world, trace_dir, test_seed)`（本轮有冻结轨迹）
  - 每回合将 RNN 状态置零；learned 臂动作为 `deterministic_argmax`（`policy_rng = np.random.RandomState(cli.seed)` 只用于 baseline 分支）
  - 回合结束 `env.close()`，再进入下一 `test_seed`
- 因此：**固定 test_seed + 冻结轨迹 + 同一模型与 flags 时，环境与 CPU/PyTorch 主 RNG、轨迹回放流，是按回合从该 seed 重建的**，不是依赖“上一回合结束时的 RNG 快照”。断点若只续跑尚未写出完整 per-seed 文件的种子，在这一层面上有独立性基础。
- 限制（未在本轮用非盲测消掉，故不宣称已证明跨进程逐回合结果与 200 回合连跑逐 bit 一致）：
  - `evaluate()` / `env.seed()` **没有** `torch.cuda.manual_seed` / `manual_seed_all`。作业在 `--device cuda` 上跑；`__main__` 里有 `cudnn.deterministic = True`，但这不等于已证明 CUDA 流与“连跑中的第 k 回合”完全一致。
  - runner / 模型对象在作业内复用；理论上不应向下一回合泄漏策略状态（RNN 每回合清零，`prep_rollout` 只在作业开始时调用），但没有本轮对照实验。
  - `evaluation_dir.mkdir(..., exist_ok=False)`：官方入口**不能**把续跑写进已存在的 `evaluation/`，也就不能在原失败目录里追加。这反而保护了现场。

## 3. 328 条 per-seed 记录不能恢复正式计分

正式逐步指标只在回合结束时由内存中的 `workflow_record(...)` 生成，在全部 200 回合结束后才写入 `workflows.jsonl`，并由其汇总进 `summary.json` 的逐 episode 字段：

- `admitted` / `arrived` = `len(records)`
- `success` / `late` / `failed` / `unfinished` / `completed` 来自各 workflow 的 `success`、`completed`、`status`、`makespan`
- `WSR`、`AMS`、`CDC` 同样只来自这些 workflow 记录
- 冻结 `independent_recompute.py` 明确要求每个作业具备 `summary.json` 与 `workflows.jsonl`，且种子集合为 26001–26200

三个失败作业的 `evaluation/` 中，除 per-seed 文件外只有 `effective_config.json`。**没有** `workflows.jsonl`、`summary.json`，也没有其它含正式结局字段的文件。

已对照完整作业 A_s1_C0 种子 26001 的文件内容：

| 来源 | 实际含有 | 是否含正式 success / admitted / AMS / CDC / late / fail / unfinished |
| --- | --- | --- |
| `actions_seed*.jsonl` | `slot, actions, alpha_cloud, action_selection` | 否（`final_slot` 至多可从最大 slot 对照，不是计分） |
| `assignments_seed*.jsonl` | `slot, workflow_id, subtask_id, assigned_agent_id, preferred_agent_id` | 否：无 start/finish、placement 设备号、makespan、cdc、status、success |
| `decisions_seed*.jsonl` | 决策与 `exec_device` 等 | 否：无完成时刻与 CDC / success |
| `exo_seed*.jsonl` / `exo_hashes_*.json` | 外生快照与 trail hash | 否（身份/一致性证据，不是结局） |
| `reward_totals_seed*.json` | 全 0（`_reward_comp_log` 为空） | 否 |
| 冻结输入 `test_seed_*.json` | 外生 workflow 身份与 DAG，**不含** success / makespan / cdc_kb / finish_time | 否 |

因此：**不能**把 328 组文件当作正式有效回合，也不能自行回填无证据的 success / admitted / AMS / CDC / late / fail / unfinished。若要得到这三个作业的官方 `workflows.jsonl` / `summary.json`，必须重新执行官方 `evaluate()` 计分路径（见第 5 节方案 A），而不是从残缺日志“复算补全”。

这 328 组作为**只读现场**仍然有价值：必备 per-seed 文件齐全、JSON 可解析、种子从 26001 连续，可用于日后整作业重跑后的 actions / exo trail **对照**，但不能参与 WSR 主统计，也不能与新结果混选。

## 4. 为什么不能盲目调用原入口，以及视觉化修复为何尚未落地

冻结 `run_eval_32.py` 在存在 failed / partial 时写入 `RESUME_GAP.json` 并 `SystemExit`，**不会**跳过失败作业去跑 25 个 absent，且会在 `acquire_driver_lock()` 时覆盖现场锁。t164 原文就是“提交缺口、失败作业不覆盖不补跑”，不是“过滤 failed 后继续”。直接再跑原入口只会失败并改现场，本次未调用。

两个失败作业的 stderr 已记录为 `visualize.py` `render_summary` → `plt.tight_layout` → matplotlib `RendererAgg` 的 `MemoryError: bad allocation`（16:49:10）。`QueueVisualizer` 默认每 50 slot 出图；`tight_layout` 发生在 `plt.close()` 之前。关闭或跳过这类非计分图像属于可研究的资源修复，但正式改 `evaluate` 路径或 visualizer 必须先证明不影响动作、环境状态、随机数消耗与计分，保留原代码 diff 与前后哈希，并用非盲测输入验证。本轮**没有**落地该补丁，也没有改 official 代码。ratio20 的 exit=4294967295 仍无 traceback，原因保持未知；不用当前内存解释旧故障。

## 5. 整体恢复路径：现在不可在授权内直接启动；最小待决策方案

要在“不覆盖、不丢 800、不重复计数、语义不变”下收齐 32×200=6400 正式记录，三个 failed 作业缺少官方 workflow/summary，且残日志无法复算。**可靠逐回合 resume（只跑未完成种子并把 328 当作已正式计分）在证据上不成立**，因此不能写死“原 328 + 新跑剩余种子”的取用规则并启动。

下面是给用户的**最小待决策方案**。在用户选定之前，不启动恢复 driver，以免只跑出无法纳入 6400 正式判定的半套结果。不擅自执行会重跑 328 的方案，也不覆盖或混选。

### 方案 A（需明确授权才执行）：三个失败作业整作业新 attempt 重跑，原目录只读

- 不改 job spec：仍是 `--eval_episodes 200 --eval_seed_base 26001`、同一 26001–26200 轨迹、同一 A2 检查点、同一 device 与场景 flags，官方 `revision_experiment.py evaluate`。
- **原** `eval/A_s2_C0`、`A_s2_slack3`、`A_s2_ratio20` 及对应 `logs/*_FAIL.json` **只读不动**。
- 新结果写到独立 attempt 目录（建议仍在 D: 下，例如 `D:\hdas_t164u\p16_a_independent_26001_20261120_t177u_attempt2\eval\...`），不写入原 evaluation 目录。
- **取用规则预先写死、无择优**：这三个作业的正式统计**只引用新 attempt 中完整通过校验的作业**（须有 26001–26200 的 summary + workflows）；原 328 只作对照，不拼进正式 WSR，不在新旧之间按指标挑选。已验收的 4 个 A_s1 作业仍只引用原 OUT，不重跑。
- 可选对照（不是门禁、不是挑选依据）：新 attempt 中 26001–26165 / 26158 / 26005 的 actions / exo trail 与旧 328 比对，差异只记录。
- 25 个 absent 作业可用同一份已提交的 t177 技术恢复驱动，在不改 job spec、不碰 complete/failed 原目录的前提下新跑（写原 OUT 的空槽或同一 attempt 树均可，但须在启动前把索引规则写进提交记录）。
- 这是**另行的整作业重跑**，会重新执行失败作业里那 328 个已写种子。按 t177 要求，本轮**不执行**，留给用户决定。
- 若还希望加上“不生成性能图像 / 及时 close figure”的补丁，必须先单独提交 diff、前后哈希和非盲测（一次连跑 vs 补丁后）一致性证明，再并入该 attempt；否则重跑仍使用未改的 official 代码（仍有 MemoryError 风险，需在授权时一并考虑资源策略，但不得以改 N/device/并发作为默认手段）。

### 方案 B：只续跑三个作业的剩余种子（26166–26200 等），把 328 当正式结果合并

- **本轮判定不可行。** 328 无法恢复正式 success/admitted/AMS/CDC/late/fail/unfinished。合并会把不能复算的文件当成有效回合，或被迫回填无证据数据。不采用，不启动。

### 方案 C：先只启动 25 个 absent，三个失败作业继续挂起

- 技术上可以用追加驱动过滤 complete/failed、只提交 absent，且不覆盖原目录；25 个完整作业以后可以并入索引。
- 但 6400 正式判定仍然缺 3 个作业；t177 要求“整体恢复路径先可判定再启动”“别产生无论如何无法合并的结果”。在方案 A（或其它能填补这 3 个作业官方记录的授权）未选定前，**本轮不单独启动 25**。

## 6. 本轮实际动作

- 已做：现场与 181e013 核对、官方 evaluate 逐步重置与计分路径核查、328 文件字段核查、本修订记录。
- **未做**：启动恢复或原 driver；解除现场锁；重跑 800 或 328；改 official / 冻结脚本；改 N、device、输入、模型、统计或通过条件；停止其它项目；向 E 盘复制原始大数据。
- 启动状态：未启动，无新 PID，进度仍为 4 complete / 3 failed / 25 absent，正式验收 800/6400。

本记录提交后的 Git SHA 见提交说明。原始大数据仍只在 D 盘。
