# 探索性配置矩阵：参数选择依据（训练前冻结）

日期：2026-11-21（Asia/Shanghai, UTC+8）
实现提交：`b8b5355`（`code/c0_r1_p0_20261103`，分支 `exp/grid-20261121`）
状态：**探索性诊断**，不是盲测，不构成最终验收。

## 1. 基准：当前实际生效的 C0

完整记录见 `C0_ACTUAL_EFFECTIVE_20261121.json`，来源为：

| 来源 | 用途 |
|---|---|
| `data/revision_runs_20261024/fairness_protocol/c0_freeze/C0_effective_config_frozen.json` | C0 环境冻结值（slack=10、cloud 20 GHz、并发 2、50 Mbps、0.03 s、f_ref=10 GHz） |
| `data/revision_runs_20261024/p16_balanced_20261117/eval/A_s1_C0/evaluation/effective_config.json` | 最近一次 C0 实际评估的 env 导出（dag_num_tasks=8、dag_ratio=10、num_agents=10、training 8000） |
| `data/revision_runs_20261024/p16_balanced_20261117/train/A_s1/manifest.json` | num_servers=4、num_clouds=1、完整训练 flags |
| `data/revision_runs_20261024/p15_eft_kl_20261113/runs_p15/seed1/manifest.json` | 当前 H-DAS（P14 EFT-KL）训练 flags 的基准 |

三者一致：**C0 = {dag_num_tasks 8, dag_ratio 10, deadline_slack 10, M=4, C=1, N=10,
cloud 20 GHz / 并发 2 / 50 Mbps / 0.03 s, f_ref 10 GHz, 8000 训练 slots}**。
本轮不改变其中任何一个参数，只改变 DAG 大小与边缘服务器数量。

## 2. 两个 DAG 大小：8 与 20

| 取值 | 依据 |
|---|---|
| **8** | 当前 C0 生效值（p16 C0 评估与 A 臂训练均使用 8） |
| **20** | ① 论文 DAG 规模实验的取值集合为 \|V_k\|∈{5,10,15,20}，20 是论文已覆盖的最大值，不构成外推；② 代码硬约束：`actor_context.capture_actor_context` 的 GAT 节点固定为 20，`len(workflow.tasks) > 20` 会显式抛错拒绝静默截断。因此 20 是**代码支持的最大 DAG 大小**。 |

选择 8→20 的对比度最大且两端都有依据；不选 12/15 是为了避免与既有 stress 场景
（n=12）混淆，也不选 >20 以免触碰未支持的节点填充。

## 3. 两种边缘服务器数量：4 与 8

| 取值 | 依据 |
|---|---|
| **4** | C0 生效值；论文 Table 的 Edge Servers (M)=4；`--num_servers` 代码默认 4 |
| **8** | 论文资源面缩放实验的 M∈{2,4,6,8} 上界；代码 `tools/check_actor_consistency.py` 已把 `H-DAS_M8` 作为受支持配置；`simple_spread.make_world` 对任意 M≥1 建服务器并以 2–10 GHz 线性分配频率 |

M=8 同时是 `--max_servers` 的填充宽度，保证一个策略可覆盖 M∈{4,8}。

## 4. 固定为 C0 的参数（明确不改）

- `deadline_slack = 10`：**不使用 slack3**（任务要求）。
- `dag_ratio = 10`：C0 的到达强度，不改成 ratio20。
- `num_agents = 10`、`num_clouds = 1`、`dag_type = general`。
- cloud 20 GHz / `cloud_max_concurrency` 实际 2 / `cloud_backhaul_mbps` 50 /
  `cloud_latency` 0.03 s / `f_ref` 10 GHz；`fix_edge_queue`、`assign_before_decision`、
  `cdc_count_cloud_transfer`、`cloud_requires_edge_uplink`、`fix_cloud_load_obs` 全部保持。
- 方法本身不变：同一 H-DAS（P14 固定 EFT 先验 λ=6.978305848598663，KL β=0.020537156734731235），
  只改训练分布与接口填充。

## 5. 训练预算与停止规则

| 项 | 值 | 理由 |
|---|---|---|
| 单种子总预算 | **32000 slots** | 4 个单元 × 每单元 8000 slots，使每个单元获得与当前 C0 H-DAS 完全相同的训练预算 |
| 每单元曝光 | 8000 slots（≈32 回合） | 与 p16 C0 训练预算一致，避免“四单元共享 8000”导致每单元只有 2000 slots |
| 停止规则 | 固定预算，无早停、无按结果延长 | 任务要求 |
| 采样 | 每 4 个训练回合一个无放回置换，四单元各一次 | 与已冻结的 P16 balanced 采样器同一约定 |
| 训练种子 | **1,2,3,4** | 项目标准训练种子；四种种子全部报告，不挑最优 |
| checkpoint | `num_env_steps` 结束时的 `models/` | 与既有 manifest 约定一致 |

## 6. 训练/验证分离

- **训练输入**：在线生成（`DAGGenerator` + 到达 RNG），不使用任何冻结轨迹；
  四个单元按回合均衡采样。
- **验证输入**：冻结轨迹 `28001–28040`（40 个独立输入块），在冻结之后才生成；
  训练过程从不读取这些轨迹。四单元共用同一批输入（n8 轨迹用于 M=4/M=8 两格，
  n20 轨迹同理），因此单元间与种子间按输入块配对。
- `28001–28040` 经审计为本项目未使用区间：既有轨迹目录最高到 `27001–27040`
  （另有 `26001–26200`），`28xxx`/`29xxx`/`30xxx` 无任何轨迹文件或目录。

## 7. 基线

同一批冻结轨迹上比较：

- **HEFT**（规则，min-EFT，`--baseline heft`）——所有四格可用，原生接口。
- **Cloud-Greedy**（规则，`--baseline cloud_greedy`）——所有四格可用，原生接口。
- Flat-MAPPO / MADQN 的已训练检查点只存在于 M=4、n=8 的 C0 设置；在 M=8/n=20
  上没有同协议检查点，故**不作为本轮四格基线**，避免用异构训练预算冒充同输入比较。
  这一点在最终报告中明确写出。

## 8. 指标

- **WSR**：`100 × 成功数 / 接纳数`；未完成与失败均计不成功。报告按回合等权平均
  （与 p16 协议一致），并同时报告逐回合明细。
- **AMS**：已完成工作流的平均 makespan。
- **CDC**：已完成工作流的平均跨设备数据量（placement-based KB）。
- 动作选择：确定性 argmax。
- 评估窗口：slot≤200 接纳到达，随后排空至截止期（上限 2000）。
