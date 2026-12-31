# t157u 有限分析执行方案（提交后执行；不启动 P16）

时间：2026-11-16（Asia/Shanghai）。本文件与评估脚本、完整性核查脚本、配对脚本及 `GRADIENT_DIAGNOSIS_SPEC.md` 同时提交，**早于** 16 个 P14-on-22001 评估作业和任何梯度测量。本轮是开发分析，不改写 P14/P15 历史门槛，不训练、不扩 24k、不改 β、不改模型、不改稿件，不启动 P16。

硬性保留：全部旧数据与失败尝试；`stash@{0}` 不动；21001–21020 与 23001–23020 继续封存（不生成、不打开、不读取、不评估）；其他已占用或保留号段不碰。输出写入新目录，不覆盖 `evals_8k_22001`、`evals_8k_20001` 或任何官方检查点。

数据根：`E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024`（不是 repo/data）。

---

## 1. 检查点盘点

实测时间 2026-11-16 11:20 起（Asia/Shanghai）。P14 四种子最终 8k 与 P15 四种子 2k/8k **全部存在**。各种子 `models/actor_agent0.pt`、`complete.json` 中的 sha256 与 `models/checkpoint_slots_8000/actor_agent0.pt` 三者一致。P14/P15 均另有 4k、6k 中间点，本轮评估不用，诊断只用 P15 的 2k 与 8k。

### P14 最终 8k（只读；本轮仅用于 16 作业评估）

配置：`--eft_kl_beta 0.001`，`--eft_fixed_prior`，`--eft_fixed_prior_scale 6.978305848598663`，`--seed` 与训练种子相同，`--train_scenario_mix`，`--c0_r1_save_every_slots 2000`，`--episode_length 200`，`--num_mini_batch 1`，`--ppo_epoch 15`，`--data_chunk_length 10`，`--gamma 1.0`，`--cloud_max_concurrency 2`，`--c0_r1_arrival_horizon 200`。种子 1 的 `manifest.git` 为 `a14245f`；种子 2–4 为 `9a64fbc`（见第 2 节）。

| 种子 | 8k 目录 | actor_agent0 sha256 | 训练 git |
|------|---------|---------------------|----------|
| 1 | `p14_eft_kl_20261112/runs_p14/seed1/models/checkpoint_slots_8000` | `2164e510c9a99696c5c568a46ab5363840a8baadd31049af52a9edb737c902ca` | a14245f |
| 2 | `p14_eft_kl_20261112/runs_p14/seed2/models/checkpoint_slots_8000` | `849017de0c6a3bac277c468740c1de4d7b03f0d23ac9fb0d56c0655c4e63c00a` | 9a64fbc |
| 3 | `p14_eft_kl_20261112/runs_p14/seed3/models/checkpoint_slots_8000` | `056b768dbc599b34c9da482a6c9d5ae0ec0327ff981e175aafdba6758e7b64b4` | 9a64fbc |
| 4 | `p14_eft_kl_20261112/runs_p14/seed4/models/checkpoint_slots_8000` | `173a410bf6266a10f54044f6703d9634aa6f33fd4c5161b9dca21cb09b1c42ac` | 9a64fbc |

### P15 2k 与 8k（只读；本轮仅用于快照梯度诊断）

配置与上表相同，仅 β 为冻结值 `0.020537156734731235`。四种子 `manifest.git` 均为 `34f4799`。`fresh_init=True`，`resume_from_p14=False`。

| 种子 | 槽位 | 目录 | actor_agent0 sha256 |
|------|------|------|---------------------|
| 1 | 2000 | `p15_eft_kl_20261113/runs_p15/seed1/models/checkpoint_slots_2000` | `bc97865411f88f80090881a2f0c87d9d0d9e94e53504a0a1f4d5f0183035cab2` |
| 1 | 8000 | `p15_eft_kl_20261113/runs_p15/seed1/models/checkpoint_slots_8000` | `eade1b4d4b916257b16f8b2617c1753b9c80f7ca166c18ae5a282d4c762617fe` |
| 2 | 2000 | `p15_eft_kl_20261113/runs_p15/seed2/models/checkpoint_slots_2000` | `67e4acc7d6430cd21a421a1ea87e66127ab1b3defd6d06ecdd5a775e7ab29510` |
| 2 | 8000 | `p15_eft_kl_20261113/runs_p15/seed2/models/checkpoint_slots_8000` | `0a433592e314730435bbc41e3af8aaf31e10406dcfc4cbeffaa938f64df62e2f` |
| 3 | 2000 | `p15_eft_kl_20261113/runs_p15/seed3/models/checkpoint_slots_2000` | `19c378dc63a0fb1156fc82a36b9261c62752e54bd8a917491a1cbda7fe255b92` |
| 3 | 8000 | `p15_eft_kl_20261113/runs_p15/seed3/models/checkpoint_slots_8000` | `e1eeddb8c954e474ea17850c2e0935df76d2d838a4fb714c708e0654e4ca02de` |
| 4 | 2000 | `p15_eft_kl_20261113/runs_p15/seed4/models/checkpoint_slots_2000` | `8d1936202e369e10886f87905d87aec49ce683ebcd3cbbd1017229d6c905713f` |
| 4 | 8000 | `p15_eft_kl_20261113/runs_p15/seed4/models/checkpoint_slots_8000` | `39225306d1a76aeb133a6dd63629a58f59c177927b56d4ea7e943812ae589ec9` |

完整 JSON 副本（含 4k/6k）：`data/revision_runs_20261024/p15_p14_paired_20261116/checkpoint_inventory.json`。本轮不补训、不更换检查点。

---

## 2. 单因素核查（P14 vs P15）

问题：两轮实现与训练参数是否真正只差 β 的确定方法及由此得到的值（`0.001` vs `0.020537156734731235`）？

**代码。** `git diff a14245f 34f4799 -- onpolicy tools src` 为空。`a14245f..9a64fbc` 只增加 `docs/p14_eft_kl/run_eval_20001.py` 与 `aggregate_p14_20001.py`（文档/评估脚本，不进入训练）。`a520680..34f4799` 只增加 `docs/p15_eft_kl/` 下的预注册、校准、有效性与 8k 驱动。训练期所用算法与工具代码在 P14 与 P15 之间没有 diff。

**训练 git 标签的非实验因素说明（必须披露，但不构成实现差别）。** P14 种子 1 在 `a14245f` 完成；种子 2–4 在 `9a64fbc` 完成。二者之间无 `onpolicy/` 或 `tools/` 变更。P15 四种子均在 `34f4799` 完成，相对 `a14245f`/`a520680` 亦无训练代码变更。

**清单 flags。** 四对种子的 flag **键集合完全相同**。除 `--eft_kl_beta` 外，**全部 flag 值逐项相同**（包括 λ、`--eft_fixed_prior`、训练种子、步数相关项、混合场景、PPO 超参、掩码相关协议开关）。P14/P15 8k 驱动除 β 来源、输出目录、以及 P15 明确 `fresh_init=True / resume_from_p14=False` 外，传给 `revision_experiment.py` 的训练命令模板一致。

**初始化。** 双方均为从原始初始化开始的 8k（P15 不从 P14 权重续训）。这是预注册的同一训练协议，不是额外因素。

**训练数据。** 双方使用相同的 `train_scenario_mix` 与相同的训练种子 1–4，因此环境/生成器协议相同。由于是 on-policy，不同 β 会使策略分叉，从而 **rollout 内容必然不同**。这是实验因素（β）的后果，不是另行引入的数据因素。本轮不把这种分叉计为“实现差别”。

**教师 / 背景 EFT / 损失归约 / 掩码。** 同一代码路径：`softmax(-λ · EFT)` 定义在合法动作上，λ 相同；无绑定 DAG 时临时 `task_e_s=3e9` 取 EFT 后恢复；`L = L_PPO + β·KL(π_EFT ∥ π_θ)`；KL 经 `mean_kl_from_logits` 与 actor 掩码归约；推理期去掉 `--eft_kl_beta`。官方 `vnrom_*.pt` 仍为不加载的空 OrderedDict（评估入口与历史一致）。

**结论（实施前核查）。** 除 β 确定方法及其冻结值外，未发现代码、初始化协议、训练生成器协议、教师、背景 EFT、损失归约或掩码上的额外实验因素。须披露的非因素差异仅有：各次运行的 git 标签不同（代码相同），以及 on-policy 数据内容随 β 分叉。

---

## 3. 16 个 P14-on-22001 作业

**先提交本方案与脚本，再启动作业。**

- 官方评估入口与 P15 22001 相同：`tools/revision_experiment.py evaluate`，由 `docs/p15_eft_kl/run_eval_p14_on_22001.py` 调用。配置取自各 P14 种子自己的 `manifest.json` flags，推理期去掉 `--eft_kl_beta`，再并入该场景的官方场景 flags。权重从该种子 `runs_p14/seed{i}/models` 复制（与 `checkpoint_slots_8000` 及 `complete.json` 的 actor0 hash 已核对一致）；不加载空 `vnrom_*.pt` 的特殊逻辑与现入口一致。
- 输入：已有冻结轨迹 `frozen_traces/settingC_22001-22020{,_slack3,_ratio20,_stress}`（各 20 个 `test_seed_*.json`）。**不重新生成**。脚本若发现轨迹缺失或不完整则直接失败退出，**不含** 任何 `generate_workflow_traces` 调用，绝不写入 21001/23001/20001。
- 恰好 16 个作业：P14 种子 1–4 × 场景 C0 / slack3 / ratio20 / stress。作业名 `p14_s{i}_{sc}`。
- **不重评** P15、EFT 规则、Cloud-Greedy、Flat、MADQN。
- 新输出目录（不覆盖旧结果）：`data/revision_runs_20261024/p15_p14_paired_20261116/evals_p14_8k_22001/`。日志：同树 `logs/eval_p14_8k_22001/`。
- 取用与恢复规则：若某作业已有 `evaluation/summary.json` 则跳过、不重复启动进程；不完整目录移到 `_failed/`（不删除）。中断后先核状态与已有 summary，只补未完成作业。
- 失败：记录退出码与日志末 30 行，不删除失败目录，继续其余作业（与 P15 驱动一致），最终非零退出。
- 空的 `CUDA_VISIBLE_DEVICES` 会被弹出，以免隐藏 GPU。

作业取用表：

| 作业 | 检查点 | 轨迹目录 |
|------|--------|----------|
| p14_s{1–4}_C0 | `runs_p14/seed{i}` 最终 8k | `settingC_22001-22020` |
| p14_s{1–4}_slack3 | 同上 | `settingC_22001-22020_slack3` |
| p14_s{1–4}_ratio20 | 同上 | `settingC_22001-22020_ratio20` |
| p14_s{1–4}_stress | 同上 | `settingC_22001-22020_stress` |

---

## 4. 完整性与输入对齐

脚本 `docs/p15_eft_kl/check_p14_22001_integrity.py` 在 16 作业之后运行。口径与 `independent_recompute_p15_22001.py` 相同，只读已有 P15 / EFT 规则结果，不改写它们。

每个新作业必须满足：

- 恰好 20 个回合，`test_seed` 为 22001–22020 的唯一集合，无重复、无缺失；`actions_seed*.jsonl` 同样 20 个唯一文件。
- 每回合工作流摘要 digest（`workflows.jsonl`，同独立复算的 `wf_digest`）与同场景已有 `p15_s*` 及 `heft_*` 一致。
- 每回合 `exo_trail_sha256` 与同场景已有 P15 / 规则一致。

任一对齐失败记入报告，不删除结果、不重跑已成功作业，除非输入本身被证明损坏（本轮预期输入已冻结且完整）。

---

## 5. 配对比较方法（分析口径，预先写死）

脚本 `docs/p15_eft_kl/pair_p15_p14_22001.py`。按训练种子 / 场景 / 回合配对已有 P15、新的 P14-on-22001、已有 EFT 规则（`heft_*`）。

- 回合 WSR_A = `summary` 中该回合 `WSR/100`；WSR_B = `success/admitted`（`admitted>0`）。报告 A 与 B 是否在 1e-12 内一致。
- 场景均值 = 20 回合等权平均；官方 `WSR_w` = 四场景等权。不使用顶层 `summary.WSR` 作为门槛统计（历史口径）。
- 报告每种子的 P15−P14、P14−EFT、P15−EFT（WSR_w 与逐场景），以及 AMS、CDC（回合等权均值；同时记录官方 summary 值）。
- **只作开发分析。不重新判定、不改写 P14 20001 或 P15 22001 的历史门槛。**

---

## 6. 有限梯度诊断

测量前规格已写死于 `docs/p15_eft_kl/GRADIENT_DIAGNOSIS_SPEC.md`（本提交一并冻结）。测量脚本 `docs/p15_eft_kl/run_p15_grad_diagnosis.py`。在 16 作业与配对之后、且规格已提交之后才运行。这是检查点快照，不是原训练梯度时序，不能回调 β，不建议下一档 β，不启动 P16。

---

## 7. 本轮交付与停止规则

新提交保留历史。交付：可决策中文报告、逐回合与 minibatch 完整证据、提交 hash、16 作业完整性/输入对齐、每种子与场景配对表/AMS/CDC、单因素核查、最多 40 个 minibatch 摘要、证据缺口、失败退出码。结果提交后停止。绝不启动 P16。
