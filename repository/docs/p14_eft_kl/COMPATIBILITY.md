# P14 基线兼容性审计（预注册前提交）

时间：2026-11-12（Asia/Shanghai）。只读审计。不改历史产物，不把旧分数带入 P14 主比较。

## 1. 当前环境与固定评估入口

当前分支起点：`feat/p12-eft-prior-20261110` HEAD `143fe333cf1a592f69f93335c5a32060dc2dc08e`，本工作分支 `feat/p14-eft-kl-20261112`。

固定评估入口：`tools/revision_experiment.py evaluate`，须展开 `--preset settingC`，并采用与 P13 相同的协议旗标：`--c0_r1_protocol --c0_r1_arrival_horizon 200 --gamma 1.0 --cloud_max_concurrency 2`（其中 `cloud_max_concurrency 2` 已含于 settingC）。评估使用冻结轨迹、官方逐回合 WSR（百分数/100）、四场景等权 `WSR_w = 0.25 * Σ_sc mean_ep(WSR_sc)`。启发式基线经 `--baseline heft|cloud_greedy` 走同一入口，不加载检查点。

当前环境相对 2026-10-24 / 2026-11-02 基线训练时的主要已证实差异包括：float64 EFT 路径与流修复（P12）、背景作业会占用资源且取消不退还（`8b63a29` 复核）、settingC 预设、四场景评估协议。

## 2. 各方法

### 2.1 固定 EFT 放置规则

- 无检查点。实现：`onpolicy/utils/eft_rule_placement.py` + `tools/revision_experiment.py:_heft_action`。环境固定出队/绑定顺序；在合法位置选预计最早完成；upward rank 计算但不用于排序。
- 与当前评估入口兼容（P13 已在 19001–19020 上用官方 evaluate 跑通）。本轮在新开发回放上 **重跑**，不沿用 19001 或其他号段的规则分数。

### 2.2 Cloud-Greedy

- 无检查点。走 `--baseline cloud_greedy`（非 `cloud_greedy_legacy`）。与规则同样在当前入口下重跑，不沿用旧分数。

### 2.3 Flat-MAPPO

既定训练方案来源：`data/revision_runs_20261024/c0_r1/multiseed/C0_R1_MULTI_SEED_REPORT.md`（基准提交 de8cef3 的 C0-R1 扩展；种子 1–3，24000 环境时隙含排空；case `flat_hist`）。

```
python tools/revision_experiment.py train --case flat_hist --seed {1,2,3} --steps 24000
  --preset settingC
  --env_flags "--c0_r1_protocol --c0_r1_arrival_horizon 200 --gamma 1.0"
```

主结果为最终 24k 检查点，不以开发集最好检查点替代。

另有更早的 `data/revision_runs_20261024/flat_seed{1,2,3}`（2026-10-24，`code/current` @ `96da343`，8000 步，gamma=0.99，无 c0_r1_protocol，`evaluation_protocol=revision_fixed_cohort_v1`）。这不是 C0-R1 既定方案，且环境更旧。

**兼容性判定：现有 Flat 检查点与当前环境/官方四场景评估入口不兼容，必须按 C0-R1 既定方案在当前代码上补训。** 理由：检查点训练于 float64/流修复/背景作业语义复核之前；原评测仅为 C0 回放 10041–10060，不是 settingC 四场景同输入协议；不得把那些未配对或不同环境的分数代入 P14。补训保持种子 1–3 与 24k 预算，不改网络与 `flat_hist` 超参，不加 `train_scenario_mix`（原方案没有），不把预算改为 8k（那不是该基线的既定预算）。评测只用最终 24k。产出写入新目录，不覆盖旧运行。

### 2.4 Adapted MADQN

既定训练方案来源：`data/revision_runs_20261024/c0_r1/madqn_20261102/C0_R1_MADQN_MULTI_SEED_REPORT.md`；代码入口 `tools/c0_r1_madqn.py`（独立 worktree 报告基于 414c4e0 / `exp/c0-r1-madqn-20261102`）。种子 1–3，每种子恰好 24000 时隙（含排空）；gamma=1；epsilon 1.0→0.05（跨 24000 槽）；回放容量 10000，预热 256，batch 64，lr=1e-3，MLP 13→128→128→6；主结果为最终 24k，不以开发集最好检查点替代。该报告写明当时「未重训」之后的统一验证被推迟；本轮若需对照则补训。

原训练与评测为 C0-R1 在线生成 / 10041–10060 类开发回放，环境早于当前 float64 路径、流修复与背景作业语义复核。官方 `revision_experiment.py evaluate` 只加载 MAPPO actor，不直接加载 MADQN。

**兼容性判定：现有 MADQN 检查点与当前环境/四场景官方评估协议不兼容，必须按既定 24k × 种子 1–3 方案在当前代码与当前环境上补训。** 不把预算改为 8k，不增加第 4 个种子，不按 WSR 调参。评估须使用与其余方法相同的冻结轨迹与官方 WSR 口径；若需薄封装以把 `c0_r1_madqn.py evaluate` 接到同一轨迹与摘要格式，只改评估衔接，不改训练配方。产出写入新目录，不覆盖 2026-11-02 产物。不得打开或使用 A/V 上既有 MADQN 评测目录。

### 2.5 同输入要求

五种方法必须在同一套冻结工作流与外生输入上评估，并核验摘要（workflow / exo digest）。开发回放为新登记的 20001–20020，有效性通过且 β 冻结后再生成。旧号段分数一律不替代。

## 3. 背景作业上的 EFT（P14 方法定义，冻结于结果之前）

`_projected_completion_time`（`core.py` 第 915–944 行）用 `agent.state.task_e_s`，若为空则用 `agent.task.exe_data`。背景作业在 `ExecutionLifecycle.bind/prepare` 中默认 `exe_data=3e9`，但 `prepare` 发生在 `world.step()` 的 `update_agent_task_state` 里，也就是策略已经选出动作之后。因此，决策时刻（`capture_actor_context`）若智能体没有绑定 DAG 子任务（`id not in _current_agent_subtasks`），现有代码不能保证用 3e9 周期来计算 EFT。

**P14 最小定义（训练期教师与决策时刻 EFT 特征，不改变环境 step/绑定/执行）：** 若该智能体在决策时刻没有绑定 DAG 子任务，则 EFT(a) 按同一 `_projected_completion_time` 公式计算，但任务算量取背景作业默认周期 \(3\times 10^9\)。只在捕获 EFT 时临时使用该算量，不改写环境随后的 bind/execute。推理阶段不加额外规则。此定义写入预注册，先于任何开发结果冻结。
