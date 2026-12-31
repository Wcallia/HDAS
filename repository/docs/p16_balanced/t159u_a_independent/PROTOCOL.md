# t159u：P16 A 臂事后独立验证协议（冻结）

- **实验身份**：在已经看到 P16 开发评估结果之后，选择 A 臂开展的**新独立验证**。不得表述为“P16 原预注册通过”。
- **历史判定**：P16 B 臂开发门槛 **FAIL** 保持不变；P14、P15 及此前全部历史判定保持不变；不改稿、不训练、不扩展到 24k。
- **不再作为本次通过门槛**（仍须完整报告）：四个 A 种子各自超过全部基线；各场景相对 EFT 不低于 −2 个百分点。
- **封存**：`21001–21020`、`23001–23020` 不生成、不打开、不读取。
- **父提交**：`78d9c3c569338d4373b4b5545736199d26ec883d`，分支 `exp/p16-balanced-scenarios-20261117`。stash@{0} 不动。

本文件与同目录脚本、扫描证据、冻结清单必须在任何 `25001–25020` 轨迹生成或结果查看之前提交。

## 1. 输入号段与作业计数

- 拟用输入：`25001–25020`，四场景各 20 回合，同批外生输入。
- 评估对象（8 臂）：A1、A2、A3、A4；EFT 规则（`--baseline heft`，HEFT-style）；Cloud-Greedy（`--baseline cloud_greedy`，非 legacy）；Flat-MAPPO **仅 flat_s1**；Adapted MADQN **仅 madqn_s1**。
- 作业：8 × 4 场景 = **32**；逐回合记录 32 × 20 = **640**。不得沿用 48/960 或 64/1280。

数据输出根目录（新建，不覆盖 P16 开发目录）：

`data/revision_runs_20261024/p16_a_independent_25001_20261119/`

## 2. 主指标（口径 A，不得与微平均混用）

1. 回合 WSR = 按期成功工作流数 / 该回合接纳工作流数（比率，不用官方百分数字段替代复算）。
2. 场景 WSR = 该场景 20 个回合 WSR 等权平均。
3. 模型综合 WSR = 四场景等权平均。
4. A 臂综合 WSR = A1–A4 综合 WSR 等权平均。

工作流合并微平均可另列，不得与主指标混用。出现零接纳回合、缺失记录或无法复算：停止，记 **NOT_ASSESSABLE**，不得删回合或补值。

工作流级（非任务级）成功/迟到/失败/未完成：`success = completed and makespan <= deadline`；迟到 = 已完成但未按期成功。官方 `workflows.jsonl` 与 `summary.json` 的 episodes 字段（`test_seed, admitted, success, late, failed, unfinished, AMS, CDC, exo_trail_sha256`）及逐工作流 `status/completed/success/makespan/deadline_*` 足以复算，本次不改生产记录格式。

## 3. 通过条件（必须同时满足才记 PASS）

1. A 臂四种子平均综合 WSR **分别严格大于** 四条固定基线的综合 WSR（完整精度，有理数比较）。
2. 下述四项单侧配对检验经 Holm 校正后的 p 值均 ≤ 0.05。
3. 预定 32 作业全部完成，模型、共同输入、逐回合记录与指标复算均通过核验。

性能可判定但未全满足： **FAIL**。数据不完整、输入不一致、或统计前提无法核实： **NOT_ASSESSABLE**，不得把技术缺失写成性能 FAIL。

## 4. 统计分析

将同一评估种子在四个场景中的结果组成一个数据块。对每条基线和每个数据块 j：

`d_j = mean_4scenarios( mean_{A1..A4}(episode WSR_{j,sc,A}) − baseline episode WSR_{j,sc} )`

每条基线 20 个配对差。不得把同一输入上的四个 A 模型或四个场景当作额外独立样本。

对每条基线的 20 个 `d_j` 做单侧单样本 t 检验，H1：mean(d) > 0；四项 Holm 校正。报告原始 p、校正 p、平均差、单项双侧 95% t 置信区间（不是多重校正后的同时区间）、差值分布及 n=20 小样本限制。

若样本方差为 0，t 检验不可用，统计条件记 NOT_ASSESSABLE，看到结果后不得更换主检验。

补充：对 20 个完整数据块有放回再抽样 20,000 次，块内场景/A 模型/基线配对保持不变；`numpy.random.Generator(PCG64(20261119))`；报告 2.5% 与 97.5% 分位数；分位约定为 NumPy 1.26 `percentile(..., method="linear")`。该分析只作敏感性，不替代通过条件。实现见 `stats.py`，合成单元测试见 `test_stats_synthetic.py`（禁止访问盲测数据）。

## 5. 评估种子独立性（运行前核查结论）

生成工具 `tools/generate_workflow_traces.py`：每个 `test_seed` 调用 `generate_one(ts)`，使用独立的

- `random.Random(test_seed + 900000)` 到达；
- `DAGGenerator(seed=test_seed + 0)` DAG；
- `random.Random(test_seed + 700000)` 偏好元数据；
- `np.random.RandomState(test_seed + 800000)` 任务类型。

评估循环（`tools/revision_experiment.py` 与 MADQN `evaluate_checkpoint`）对**每个** `test_seed` 重新 `random.seed` / `np.random.seed` / `torch.manual_seed` / `env.seed`，并 `install_trace_replay(..., test_seed)`；外生 mobility/channel/init_pos 使用 `test_seed + {600000,500000,400000}` 的独立 `RandomState`。不是跨回合延续的单一全局流。

偏移量最小间隔为 100000，评估种子间距为 1–19，不同流之间不会因偏移撞车。同一 `test_seed` 在四场景中因 `deadline_slack` / `dag_num_tasks` / `dag_ratio` 不同而相关，符合“块内可相关、20 块间独立”的预声明。无跨种子共享随机流或共享生成缓存。

因此 20 个数据块可视为独立生成。若本结论在实现变更后不再成立，应记 NOT_ASSESSABLE。

已知限制（不改变外生独立性）：评估循环未对每个回合调用 `torch.cuda.manual_seed`；动作为 `deterministic_argmax`，规则基线平局为最小 EFT、最低动作下标。本次不改该生产路径。

## 6. 生成与评估执行（仅冻结提交之后）

- 生成：对四场景分别调用 `generate_workflow_traces.py --preset settingC --seed_start 25001 --seed_end 25020`，并传入该场景的 slack/tasks/ratio，`--out_root` 指向新目录下对应场景文件夹（工具会写出 `settingC_25001-25020`）。先写 SHA-256 再评估。
- 评估：与 P16 开发评估同一入口 `revision_experiment.py evaluate`（MADQN 为 `train_adapted_madqn_settingA.py evaluate --device cpu`）。A 臂加载正式 `checkpoint_slots_8000` 的全部 `*.pt`（含 ValueNorm 与 meta）。从训练 manifest 去掉 `--train_scenario_mix` / `--train_scenario_balanced` / `--eft_kl_beta`，并加上场景 flags。`--eval_episodes 20 --eval_seed_base 25001`。
- 不训练、不调参、不换检查点；不按结果补跑、补回合、改门槛或换种子。任一作业失败：保留退出码与日志末 30 行，停止报告，不自行补跑。中断不完整同样保留并停止。
- 不得把训练 `complete.json` 当作评估完成；完成标志为该作业 `evaluation/summary.json`。
- 每作业核验 20 个唯一回合 `25001–25020`、工作流内容/admitted/`exo_trail_sha256` 一致、无重复缺失。

## 7. 解释性报告（非新增门槛）

完整报告 A1–A4 各自及四种子平均的综合 WSR、各场景 WSR、相对四条基线的差值，以及 AMS、CDC、迟到、失败、未完成。场景与单种子结果用于解释。
