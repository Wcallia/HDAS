# t164u：P16 A 臂 200 评估种子独立验证协议（冻结）

- **实验身份**：在已经看到 25001–25020 独立验证 **FAIL** 之后新制定的验证。不得与旧 20 块数据合并，不得表述为 P16 原预注册通过。
- **历史判定不变**：t163u FAIL、P16 B 臂 FAIL、P14/P15 及此前全部历史判定保持不变。不改稿、不训练、不挑模型、不改 tex。stash@{0} 与无关项目 189.21 不动。
- **不再作为本次门槛**（仍可在最终报告中描述）：四个 A 种子各自超过全部基线；各场景相对 EFT 不低于 −2 个百分点。不引入新的主条件。本次**不包含 bootstrap**（旧补充bootstrap不自动成为必需，也不另设敏感性门槛）。
- **封存**：`21001–21020`、`23001–23020` 不生成、不打开、不读取。
- **父提交**：`ecce330c02fb8f21e7b96abf7444196dc78dfd9f`。

本文件与同目录脚本、扫描证据、预算、冻结清单必须在任何 `26001–26200` 轨迹生成或新结果查看之前提交。

## 1. 输入、模型与作业

- 输入：`26001–26200`，四场景各 200 回合，同批外生输入（审计见 `SCAN_REPORT.md`）。
- 评估对象：正式 A1–A4 固定 8k（含 ValueNorm 与 meta 的 31 个 `*.pt`）；EFT（`--baseline heft`）；Cloud-Greedy（非 legacy）；Flat-MAPPO **仅 flat_s1**；Adapted MADQN **仅 madqn_s1**。完整模型哈希与正式加载子集区分：inventory 核验 31 项（Flat 含清单中的 training_state 哈希）；官方 `evaluate()` 只加载 actors（A 另加 meta）`torch.load(..., weights_only=True)`；`training_state.pt` **只哈希、不加载**。
- 作业：8×4=**32**；逐回合记录 32×200=**6400**。
- 输出根：`D:\\hdas_t164u\\p16_a_independent_26001_20261120`（理由见 `BUDGET.md`）。不覆盖任何旧输出或冻结脚本。

## 2. 主指标

1. 回合 WSR = 按期成功数 / 接纳数（完整精度有理数）。
2. 场景 WSR = 该场景 **200** 个回合 WSR 等权平均。
3. 模型综合 = 四场景等权。
4. A 臂综合 = A1–A4 综合等权。

不得与工作流合并微平均混用。零接纳、缺失、无法复算：停止，记 **NOT_ASSESSABLE**，不得删回合或补值。

## 3. 通过条件（必须同时满足才记 PASS）

1. A 臂四种子平均综合 WSR **分别严格大于** 四条固定基线（完整精度）。
2. 下述四项单侧配对检验经 Holm 校正后的 p 值均 ≤ 0.05。
3. 预定 32 作业全部完成，模型、共同输入、逐回合记录与独立复算均通过核验。

性能可判定但未全满足：**FAIL**。数据不完整、输入不一致、统计前提无法核实、零方差、零接纳不可复算：**NOT_ASSESSABLE**。不得把技术缺失写成性能 FAIL。

## 4. 统计分析

同一评估种子在四场景中组成一个配对数据块。对每条基线：

`d_j = mean_4scenarios( mean_{A1..A4}(episode WSR_{j,sc,A}) − baseline episode WSR_{j,sc} )`

共 200 个差值，单侧单样本 t 检验，H1：mean(d)>0，**df=199**。上尾概率使用 `scipy.stats.t.sf`，并以 `t.logsf` 记录对数 p；极小 p 用科学计数/logp 表示，**不得显示为精确的 0**。四项 Holm 单调校正。报告平均差、原始及校正 p、单项双侧 95% t 区间（不是同时区间）、差值分布与前提。结论限定于这四个固定 A 检查点与固定基线在约定输入生成分布上的平均比较，**不能声称训练种子总体显著**。

方差为 0：统计条件 NOT_ASSESSABLE，看到结果后不得更换主检验。

实现：`stats.py`；合成测试：`test_stats_synthetic.py`（禁止访问评估数据）。独立复算：`independent_recompute.py`，不导入主聚合脚本。

## 5. 执行、预检与恢复

- 冻结提交之后才生成：四场景 `generate_workflow_traces.py --preset settingC --seed_start 26001 --seed_end 26200`，先写 SHA-256 再评估。
- 正式评估入口与上一轮相同（`revision_experiment.py evaluate`；MADQN 为 `train_adapted_madqn_settingA.py evaluate --device cpu`）。`--eval_episodes 200 --eval_seed_base 26001`。从训练 manifest 去掉 `--train_scenario_mix` / `--train_scenario_balanced` / `--eft_kl_beta`，加上场景 flags。
- 预生成官方预检使用 `--allow-pending-traces`，核验模型、32 个作业规格、字段与 training_state 只哈希，不启动评估、不重演旧的 training_state 加载错误。轨迹落盘后再做完整预检。负测试只在副本上改哈希或删文件；旧模型只读。
- 不训练、不调参、不换检查点；不按结果补跑、改门槛、改 N 或早停。
- 技术中断：作业级恢复，见 `BUDGET.md` 与 `run_eval_32.py` 的 lock / complete / failed / partial 分类。无法可靠恢复则提交缺口，不补值、不换输入、不丢回合。若需改模型、评估语义、生成规则或主分析：停止报告。

## 6. 交付

完整逐种子、逐场景 WSR 以及 AMS、CDC、迟到、失败、未完成，并给出 A 四种子平均。交付本冻结与审计、依赖与模型/输入哈希、逐回合与逐工作流记录、一致性核验、统计与复算脚本、原始日志、最终报告和 Git SHA。原始数据不必全部进入 git，但哈希清单与路径必须提交。不用 Canvas 代替仓库文件。
