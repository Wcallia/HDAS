# t168u 技术中断核查与恢复缺口（RESUME GAP）

- 记录时间：2026-11-20 17:26 Asia/Shanghai（UTC+8）
- 性质：技术中断现场核查与冻结恢复规则适用结论。本文件**不是**评估完成报告，也**不是**已恢复续跑的声明。
- 工作流：同一 t164u / t168u 冻结协议（n=200，26001–26200 × 4 场景，A1–A4 + 4 固定 baseline = 32 job / 6400 episode）。
- 分支：xp/p16-a-n200-26001-20261120
- 冻结提交（仍为当前 HEAD 祖先 / HEAD）：d25a5bd7f70185d08edc373e4147180ea3d74bd3（freeze body）、e4c2ce7777aa9a14bcd17769417aa879cce01bb（freeze SHA record）、1dd2453076af367859ba978284131bf1637c54cd（800 输入清单，现 HEAD）
- 原始输出（未搬迁、未覆盖）：D:\hdas_t164u\p16_a_independent_26001_20261120
- 项目指针（保留）：E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024\p16_a_independent_26001_20261120_t164u
- 本记录与只读快照：docs/p16_balanced/t164u_a_n200/evidence/t168u_interrupt_20261120_1716/（仓库）以及 D 盘同名 evidence 目录。原始评估数据仍只在 D 盘。

## 1. 进程与锁（避免 PID 复用误判）

核查时刻 2026-11-20 17:16:12 Asia/Shanghai，以及再次核对 17:25:58：

- **没有**任何活的 
un_t164u.py / 
un_eval_32.py / val_seed_base 26001 / 
evision_experiment.py evaluate 指向本 OUT 的进程。未派第二 driver，也未发现并行 worker。
- 原 PID 均已不存在，且当前系统中这些 PID 上没有新进程（因此不存在“同号新进程仍活着”的复用误判）：130740（包装 PowerShell）、121296（
un_t164u.py eval）、**126288**（
un_eval_32.py run，driver.lock 所记）、以及当时四个 worker 132352 / 121788 / 28176 / 61804。
- driver.lock 仍在 OUT 根目录，内容仍为 pid=126288、argv=
un_eval_32.py run --report ...\preflight.json，mtime 2026-11-20 14:17:24。这是**过期锁**。已复制到 evidence copies/driver.lock（SHA256 见清单），**未解除现场锁**：本次不能可靠作业级续接全部 32 job，故不启动同一入口，也不改写该锁。
- 冻结 cquire_driver_lock() 在原 PID 已死后允许覆盖写新锁。若此时启动同一入口，会改写该锁并因失败作业立即退出（见第 5 节）。因此本次没有启动。

现场另有无关项目进程，**未停止、未改配置、未抢其资源**：

- D:\pytorch_install\anaconda\python.exe：189.21 的 scripts\optimization_queue.py（创建于 16:47:08）及其后的 	argeted3d.py 作业。17:25:58 时该队列正在跑 MRI-DWI。

## 2. 驱动退出的直接记录（原因不以猜测补全）

驱动终端：C:\Users\Administrator\terminals\960556.txt（副本在 evidence copies/driver_terminal_960556.txt）。

- 启动：2026-11-20 14:17:22 Asia/Shanghai（EVAL_START_LOCAL / 	168u_eval_launch.json）
- 终端 started_at：2026-11-20T06:17:20.693Z
- 终端 nded_at：2026-11-20T08:49:12.861Z = **2026-11-20 16:49:12 Asia/Shanghai**
- lapsed_ms：9112169；status: failed；**xit_code: 1**；包装打印 EVAL_WRAPPER_EXIT 1
- 终端正文（完整，不仅最后 30 行）：

`
EVAL_START_LOCAL 2026-11-20 14:17:22 +08:00
WROTE D:\hdas_t164u\p16_a_independent_26001_20261120\t168u_eval_launch.json
RUN D:\python\python.exe -B -u ...\run_eval_32.py run --report D:\hdas_t164u\p16_a_independent_26001_20261120\preflight.json
PREFLIGHT PASS errors 0
DONE A_s1_slack3 4479.857745409012
DONE A_s1_stress 6117.69979262352
DONE A_s1_C0 6268.847292661667
STOP after failure: EVAL FAIL A_s2_ratio20 exit=4294967295
EVAL FAIL A_s2_ratio20 exit=4294967295
EVAL_WRAPPER_EXIT 1
`

小时检查时刻 17:14:46 看到进程已退出、锁仍在，与终端记录的 **16:49:12 退出**一致：驱动在检查前已经结束，不是 17:14 才退出。

val_status.json（mtime 16:05:21，SHA 见清单）在 **第一次**作业失败时写入，内容为：已完成列表仅 A_s1_slack3 / A_s1_stress / A_s1_C0（exit 0）；ailed.job = A_s2_ratio20，rror = "EVAL FAIL A_s2_ratio20 exit=4294967295"；
esume_states 全为启动时的 "absent"。该文件**没有**随后更新，因此：

- 没有列入后来完成的 A_s1_ratio20（该作业在磁盘与 evidence 上为完整作业，见第 4 节）；
- 没有列入 16:49 才写出的 A_s2_C0 / A_s2_slack3 的 FAIL 记录（这两份 FAIL.json 仍在 logs/）。

这是状态文件时间点问题，不能用 16:05 的 val_status.json 代替磁盘分类。

## 3. 三个失败作业的 exit、stderr 与最后记录

### 3.1 A_s2_ratio20（司机据以 STOP 的第一次失败）

- logs/A_s2_ratio20_FAIL.json：xit_code = 4294967295（无符号 32 位下的 -1），seconds = 206.62019181251526
- 启动 16:01:54，FAIL 写入 16:05:20
- A_s2_ratio20.err 仅 504 字节，mtime **16:01:56**（失败当时没有更新），内容只有启动时的 Gym 弃用警告，**没有 Python traceback**
- 作业日志只有 observation/action space 打印
- FAIL.json 的 	ail 同样只有上述空间打印与 Gym 警告（不足 30 行）
- 16:00–16:10 的 Application 日志中没有 python 的 Event 1000/1001；本机 CrashDumps 在该时段没有 python dump
- **失败具体原因：现有日志无法确定。** 只记录 exit=4294967295、无 traceback、无 WER/crash dump。此处不补猜测。

### 3.2 A_s2_C0

- logs/A_s2_C0_FAIL.json：xit_code = 1，seconds = 4626.418344259262
- 启动 15:32:05；stderr / FAIL 写入 **16:49:10 / 16:49:11**
- A_s2_C0.err 2658 字节。Gym 警告之后是完整 traceback，最后一行为：

`
  File "...\onpolicy\envs\my\visualize.py", line 65, in update
    self.render_summary()
  File "...\onpolicy\envs\my\visualize.py", line 125, in render_summary
    plt.tight_layout()
  ...
  File "...\matplotlib\backends\backend_agg.py", line 69, in __init__
    self._renderer = _RendererAgg(int(width), int(height), dpi)
MemoryError: bad allocation
`

调用链为 
evision_experiment.py evaluate → nv.step → compute_utilities_and_update_visualizer → isualizer.update → plt.tight_layout → matplotlib RendererAgg 分配失败。这是评估进程自己写出的异常，不是事后推断。

### 3.3 A_s2_slack3

- logs/A_s2_slack3_FAIL.json：xit_code = 1，seconds = 2988.047350883484
- 启动 15:59:23；stderr / FAIL 同样在 **16:49:10 / 16:49:11**
- A_s2_slack3.err 2658 字节，traceback 与 A_s2_C0 **同一终点**：MemoryError: bad allocation（isualize.py / matplotlib RendererAgg）

两个作业在同一秒以同一 Python 异常结束，属于日志事实。当时另一项目队列已于 16:47:08 启动，但 **不能据此写成因结论**，本记录不把它当作失败原因。

冻结驱动在第一次失败（A_s2_ratio20）后执行 pending.clear() 并 STOP after failure，但 ThreadPoolExecutor 仍等待已在跑的作业。因此 A_s1_ratio20 得以完成；A_s2_C0 / A_s2_slack3 继续跑到 16:49 自身失败后，驱动进程才以 exit 1 结束。A_s2_stress 及其余 24 个未启动作业从未被提交。

## 4. 完整性审计（已完成作业 vs 已写记录）

只读审计脚本与结果：vidence/t168u_interrupt_20261120_1716/INTERRUPT_AUDIT.json。分类函数与冻结 
un_eval_32.py:classify_existing_job 相同。官方 valuate() 只在全部 200 回合结束后才写 summary.json 与 workflows.jsonl；独立复算入口也要求这两份文件。

**不能把 1128 当作已验收完成数。**

| 口径 | 数量 | 含义 |
| --- | --- | --- |
| 计划 | 32 job / 6400 episode | 冻结目标，未改 N |
| 磁盘已写 per-seed 文件组 | **1128** | 四个完整作业 800 + 三个失败作业 165+158+5 |
| 上述 1128 中，必备 per-seed 文件齐全且 JSON/JSONL 可解析 | 1128（不完整/损坏 = 0） | 必备类型取四个完整作业全部种子的交集：ctions, assignments, decisions, exo, exo_hashes, reward_comp, reward_totals（
eward_comp_*.jsonl 在完整作业中也全部为 0 字节，属官方写出形态，不是截断证据） |
| **作业级已验收完成** | **4 job / 800 episode** | 仅 A_s1 四场景：存在 summary.json，唯一种子恰好 26001–26200，workflows.jsonl 唯一 test_seed 与 summary 一致，summary 中 xo_trail_sha256 与对应 xo_hashes_seed*.json 的 	rail_sha256 一致，summary 必备字段齐全，zero-admitted = 0 |
| 已写但**不能**作业级验收 | **328** | 三个失败作业无 summary.json、无 workflows.jsonl，冻结分类为 **failed**（有 *_FAIL.json） |
| 未启动 | **25 job** | 含 A_s2_stress 与全部 A_s3/A_s4 及四个 baseline 的四场景 |

四个完整作业（A_s1_C0 / slack3 / ratio20 / stress）：

- 各 200 回合，模型目录 31 个 *.pt 哈希与官方源及该作业 complete.json 的 checkpoint_sha256 均一致
- 冻结驱动在作业成功后已写入 vidence/eval/<job>/（含 A_s1_ratio20，provenance seconds=7094.180262804031，xit_code=0）
- 完成墙钟（Asia/Shanghai）：slack3 15:32:03（4479.86 s）、stress 15:59:21（6117.70 s）、C0 16:01:52（6268.85 s）、ratio20 16:15:38–39（7094.18 s）

三个失败作业的已写记录（**不是**作业级验收）：

- A_s2_C0：165 组，种子 **26001–26165** 连续，下一粒 26166 文件数为 0；最后一组 26165 的 
eward_totals 等文件 mtime **16:48:46**，必备文件齐全可解析
- A_s2_slack3：158 组，种子 **26001–26158** 连续，26159 文件数 0；最后一组 mtime **16:49:07**
- A_s2_ratio20：5 组，种子 **26001–26005** 连续，26006 文件数 0；最后一组 mtime **16:04:55**

这些最后一组在“per-seed 文件齐全”意义上是完整的，但官方作业输出（summary / workflows）从未写出，因此**不得**计入 6400 的已完成官方记录，也不得在未有冻结规则的情况下并入统计。

## 5. 轨迹、代码与模型哈希

- 现行 800 输入清单 SHA256 仍为 5a8484fefd44082e9f1cfc2659ee88ecc4cbda0e73bf0788c86ca5ce4c745dab，与 OUT 	race_hashes.json、已提交 docs/p16_balanced/t164u_a_n200/evidence/trace_hashes.json（commit 1dd2453）字节级一致
- 四场景各 201 个 json、200 个唯一种子 26001–26200，磁盘哈希与冻结清单逐文件一致
- FREEZE_MANIFEST.json 所记录的脚本 / 统计 / 协议 / 官方生成与 
evision_experiment.py 哈希：**无差异**
- 已启动作业的 dest models/*.pt 与官方源一致。未改样本、配置、门槛，未训练，未生成新输入，未触碰 sealed 21001/23001、历史 FAIL、stash、tex 或其他项目。

## 6. 冻结恢复规则与本次为什么不能直接续接

依据已冻结文本，而不是临时发明选择口径：

- PROTOCOL.md：技术中断为**作业级**恢复；无法可靠恢复则提交缺口，不补值、不换输入、不丢回合。若需改评估语义 / 生成 / 统计规则则停止报告。
- BUDGET.md：启动前检查 lock / PID / exit / 已完成作业 unique episode 与输入 hash；**已完成作业跳过；失败作业不覆盖、不补跑**；部分完成且无法可靠从回合中恢复的作业**保留现场，提交缺口**，不偷偷删改或换输入。禁止第二驱动。
- 
un_eval_32.py 实现：
  - classify：有 *_FAIL.json → ailed；无 summary.json 或种子集合不是 26001–26200 → partial；否则 complete
  - one_job：complete 跳过；failed / partial **拒绝覆盖**
  - 开跑前若存在任何 failed 或 partial：写入 RESUME_GAP.json 并 **SystemExit**（不会启动其余 absent 作业）
  - 注释原文：partial job present; cannot reliably mid-job resume, not overwriting

把该分类函数用于当前磁盘，结果是：

- complete：A_s1 四场景（可在未来一次**经授权且规则不变**的作业级恢复中跳过，保留这 800 条）
- failed：A_s2_C0、A_s2_slack3、A_s2_ratio20（不覆盖、不补跑）
- absent：其余 25 个
- partial：无（三个未完成作业因已有 FAIL.json 归入 failed）

若现在启动同一入口 
un_t164u.py eval，冻结驱动会在预检后发现上述 failed，写出 RESUME_GAP.json，然后立即退出，**不会**续跑 25 个未启动作业，同时会改写 driver.lock。这不是“已恢复”。本次因此 **没有启动**。

若有人改为整作业重跑那三个 failed 目录：会重复执行已经写出的 165+158+5 个种子（文件齐全的那些回合），并覆盖失败现场。冻结规则明确禁止。协议**没有**规定“把失败目录归档到某处、另开新目录重跑、再在新旧结果里挑选回合”的取用口径。本次不发明该口径。

若有人改为从 26166 / 26159 / 26006 接着跑：属于**回合级 / 作业中途恢复**。冻结驱动写明无法可靠 mid-job resume；官方 valuate() 也不从中途种子恢复写入 summary。要这样做必须改评估入口或恢复语义。按协议应先提交缺口并停止，而不是为赶进度改语义、改 device、改并发、改 N 或关掉 visualizer。

25 个从未启动的作业在作业级意义上本可新开，但冻结驱动在存在 failed 作业时**全局停止**。不修改该驱动，就不能在保留失败现场的同时自动续跑这 25 个。修改驱动不属于“已授权的环境技术恢复”（环境恢复可以在有证据的前提下处理过期锁、依赖路径、预检），而属于改恢复规则。本次不改。

**结论：提交 RESUME GAP，停止续跑。** 统计门槛与 N 不因本次中断或半程写出记录而改变。未根据任何半程 WSR 调整配置。正式 6400 尚未完成，不能做最终 t/Holm/CI 判定。

缺口要继续推进，需要用户对下列**冻结外**选项另行明确授权（此处只陈述选项，不自行实施）：例如在独立归档失败现场并保持不可覆盖的前提下，是否允许用未改语义的同一入口只跑 25 个 absent 作业；以及三个 failed 作业是否另立不覆盖原目录的处理规则。在此之前保持现场。

## 7. 资源快照（记录，不是改设置的理由）

- 17:16:12：RTX 5070 Ti 16303 MiB，已用 3667 MiB，空闲 12329 MiB，利用率 63%；计算进程表无本评估 python；可见进程为桌面/应用及上述 189.21 队列。RAM 47.12 GiB。D: 当时空闲约 163 GiB。
- 17:25:58：GPU 已用 3652 MiB，空闲 12344 MiB，利用率 27%；RAM 空闲 13.70 GiB；D: 空闲 162.23 GiB；E: 空闲 19.35 GiB（较启动前更紧，原始数据继续留 D 盘，不向 E 盘复制数十 GB）。
- 未降低 N、未改评估 device、未改 EVAL_WORKERS=4。

## 8. 路径与证据哈希

- 现场 OUT：D:\hdas_t164u\p16_a_independent_26001_20261120
- 现场只读快照：D:\hdas_t164u\p16_a_independent_26001_20261120\evidence\t168u_interrupt_20261120_1716\
- 仓库副本：docs/p16_balanced/t164u_a_n200/evidence/t168u_interrupt_20261120_1716\
- INTERRUPT_AUDIT.json SHA256：83bcaef1bd2ca53cf0cca3196a42d054c3180d87577c6b550f71bf659ad2c695
- HASH_INVENTORY_METADATA.json SHA256：f529569ca3bc8b225bf2e927eaef7609126d39a43aad147b93ee14b83d29c681
- 锁副本 SHA256：fc026d10ce580253b5d85cc77ac0333a4965bd73bd71e3bb0c39fd68db8acd7e
- val_status.json 副本 SHA256：684a09e9300dbd7dbfa2025c4097aa4b1500cc4e5997ebf003dc3ce4aa29bb3f
- 驱动终端副本 SHA256：2e66a53b7ada15a5113be3c7dcfdf156a503ba23c183621b7868ee525cbf85f4
- 轨迹清单 SHA256：5a8484fefd44082e9f1cfc2659ee88ecc4cbda0e73bf0788c86ca5ce4c745dab

原始大数据（eval jsonl、模型副本、轨迹）仍只在 D 盘，本提交只包含报告、分类审计、哈希清单和小型现场副本。
