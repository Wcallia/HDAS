# t178u 方案A技术恢复协议（追加修订）

- 提交时间：2026-11-20 18:28:25 Asia/Shanghai（UTC+8）
- 授权：用户卡片 t178s727 明确批准「同意在新目录重跑三个失败作业并继续其余25个作业，保留800回合和全部旧现场，三个失败作业只用新完整结果。」这是 t177 方案 A 的正式授权。历史冻结判断与 t164 PROTOCOL 原文不改；本文件是追加技术恢复修订，不冒称原 job 级恢复已经允许该路径。
- 依据核查：`cc30d95d3b0a1bf9fc147bdef8b9558a8e14003e`

## 1. 范围与不变项

- 原 OUT 只读：`D:\hdas_t164u\p16_a_independent_26001_20261120`
- 新 attempt（清晰独立、不覆盖）：`D:\hdas_t164u\p16_a_independent_26001_20261120_t178u_attempt2`
- 原 `driver.lock`（pid 126288，stale）**不解除、不改写**。新 driver 只在新目录创建自己的 lock。
- 不重跑已验收的 A_s1 四场景 800 回合；不生成新输入；不改 N=200、device、并发=4、模型、场景 flags、动作选择、WSR 定义、主统计与通过条件。
- 800 输入清单 SHA256 固定 `5a8484fefd44082e9f1cfc2659ee88ecc4cbda0e73bf0788c86ca5ce4c745dab`（1dd2453）。最终仍是 32×200=6400。
- 三个 failed 作业（A_s2_C0 / slack3 / ratio20）在新目录从 26001 起整作业各 200 回合重跑。旧 328 per-seed 与 FAIL 现场只读，只作审计对照，不进主统计。
- 其余 25 个 absent 作业同样由本恢复 driver 在新目录执行。新跑合计 28×200=5600。
- 封存 21001/23001 不生成不打开；stash / tex / 历史 FAIL / 无关项目不动。不杀其他进程、不清数据腾内存。

## 2. 预先写死的唯一结果索引（无择优）

见 `docs/p16_balanced/t164u_a_n200/evidence/t178u_attempt2/RESULT_INDEX.json`。

- 正式 32 作业来源唯一：
  - `A_s1_C0` / `A_s1_slack3` / `A_s1_ratio20` / `A_s1_stress` → 只引用原 OUT 已完整结果
  - 其余 28 作业 → 只引用新 attempt2 中通过完整性核验（`summary.json`+`workflows.jsonl`、唯一种子 26001–26200、退出 0）的结果
- 禁止新旧混选或按分数挑选。失败 attempt 的去留只按预先完整性与退出核验，不按 WSR。
- 新 attempt 若再失败：保留新目录现场，按同一规则核查，不无限重试、不回退到旧 328 充数。

启动前记录的原四作业哈希（须保持不变）：

| 作业 | summary.json SHA256 | workflows.jsonl SHA256 |
| --- | --- | --- |
| A_s1_C0 | 18280ef44675a334d98b987136e104e4f5ab975f52f5e35b07f10107a55355f3 | 580e42e7cb688a0bf77636615d86a0b202e423c178c5179e2cbd1aae77af4505 |
| A_s1_slack3 | a3cd978dab19b481fc3a7cc856623a2dd59ecbd815421cd1bc3590cce9ceb972 | e0594de2f07c73713c0cc9e02502f788c39e8679b09ccfdbd76d7bd5eb0ce73b |
| A_s1_ratio20 | 6bca638db7ccf690ad790bfe39b184d2ea9197e4986a79f7536b60a2a50724fd | bf47428cd469c2eec722fbe60b1d9f4ed52edfd3027c53da4e2ea125caa07e26 |
| A_s1_stress | 15b20b5b4f3ea36f36796762d01f52c1d462bd604f09fe3bb7782f517802c6ab | 6ee72df6d3c11f4926aa9359e21f6efd152d9a408437d02445413a6d508300d6 |

## 3. 恢复 driver 与评估语义

- 入口：`D:\python\python.exe -B -u docs/p16_balanced/t164u_a_n200/run_t178u.py preflight|eval`
- 实现：`run_t178u_recovery.py`。只提交 28 个作业；`HDAS_T164U_INPUT`=原 OUT（只读轨迹），`HDAS_T164U_OUTPUT`=attempt2。复用冻结 `run_eval_32.py` 的 `one_job` / 官方 `revision_experiment.py evaluate` / 同一 job spec（`--eval_episodes 200 --eval_seed_base 26001`、同一 device）。
- 过滤的只是“跑哪些作业、写到哪个 OUT、以及统一索引”，不改评估语义。
- 作业级恢复仅针对**新目录**内的 complete / failed / partial；原失败目录从不作为写入目标。`EVAL_WORKERS=4`，`EVAL_JOB_CAP_S=28800`。
- 预检覆盖：28 个恢复作业模型与官方 load 集合、absl、轨迹清单 5a8484 与 26001–26200 身份、以及原 4 个完整作业哈希。预检不得启动 evaluate 子进程。

代码哈希见 `evidence/t178u_attempt2/CODE_HASHES.json`。本修订不改写冻结的 `run_eval_32.py` / `common.py` / `stats.py`。

- `run_t178u.py` SHA256 `0fb122ac744a3d5f399745f67caf7306e977e3e0b8cb1ebe9146863aca08867f`
- `run_t178u_recovery.py` SHA256 `6c2ea5bc4552164acf7ac854d5be64ffdf43168c217fd349ca32a57f869326ba`
- `test_t178u_visual_invariance.py` SHA256 `5dfc548b6fceeb56bb8208a831c1591c3f8a7a66448ccc4a10dec40efc5ff4fc`
- `common.py` SHA256 `34559fd011a6086d50c2aed316325101f105293902be4f6dcaf9dbcf3e5ea999`（未改）
- `run_eval_32.py` SHA256 `4e910d0aa21fa6929c67e22ea49dc47dc4b5b87b0b965249ae30a00ec93a40a0`（未改）
- `stats.py` SHA256 `4eb40877064372604b145f94c99dd03d60b0a0ea4ea2f05960b0a3da09477c0e`（未改）

## 4. 绘图 MemoryError 防护与非盲测结果

两个失败作业 stderr 记录为 `visualize.py` `render_summary` → `plt.tight_layout` → `RendererAgg` `MemoryError: bad allocation`。A_s2_ratio20 为 exit=4294967295，无 traceback，原因保持未知，不编造。

已落地的候选补丁（`onpolicy/envs/my/visualize.py`）：

- 前哈希 `e923782a8c11568979497c2e4c37a5fddcd00d5283f9341e0c8d22f8d7bfb8d0`
- 后哈希 `48a00ff6a6512fe9c92f4f590aef6b62db1a202b433994bc528f0982de39a80c`
- diff：`evidence/t178u_attempt2/visual_invariance/visualize.py.diff`
- `render_summary` 开头：若 `HDAS_T178U_SKIP_VISUAL_RENDER=1` 则直接返回（跳过仅展示图像）。未设变量时仍走原渲染。
- `update` 中每次计划渲染后 `try/finally: plt.close('all')`。

非盲测：已有 t163u `settingC_25001-25020` C0 轨迹的 25001–25002 两回合，官方 A_s1 8k 检查点，`--device cuda`。不使用 26001–26200 新评估输入，不训练、不生成新轨迹。测试输出在 `D:\hdas_t164u\t178u_vis_test\`（非正式评估）。摘要已复制到 evidence。

| 条件 | visualize 哈希 | 退出 | 墙钟（秒） | 与 baseline 的 summary/workflows/actions/assignments/decisions/exo/逐 episode 指标 |
| --- | --- | --- | --- | --- |
| baseline（未改代码） | e923782a8c11568979497c2e4c37a5fddcd00d5283f9341e0c8d22f8d7bfb8d0 | 0 | 36.18 | 参照 |
| close-only（补丁，不设 skip 变量） | 48a00ff6a6512fe9c92f4f590aef6b62db1a202b433994bc528f0982de39a80c | 0 | 29.43 | 全部相同 |
| skip-render（补丁 + 环境变量=1） | 48a00ff6a6512fe9c92f4f590aef6b62db1a202b433994bc528f0982de39a80c | 0 | 26.66 | 全部相同 |

因此恢复 wrapper **设置** `HDAS_T178U_SKIP_VISUAL_RENDER=1`。这不是对所有 28 作业、全部场景或 200 回合作业生命周期的 bitwise 保证，但在该官方 evaluate 路径上，跳过仅展示图像与 finally close 未改变动作、外生轨迹、workflow 记录与官方逐步指标。不改 device / N / 并发。决策文件：`evidence/t178u_attempt2/VISUAL_PATCH_DECISION.json`。

## 5. 完成后的复算（启动后由后续监控衔接）

全部 28 个新作业完整后，按本索引（原 4 + 新 28）做独立复算 6400 episode：逐 workflow、workflow/exo 一致性、模型前后哈希、zero-admitted 等；冻结 200 块 t.sf/logsf、Holm 4、双侧 95% 单项 tCI 与完整描述；PASS/FAIL/NOT_ASSESSABLE 按原定义。不把 328 旧记录计入。
