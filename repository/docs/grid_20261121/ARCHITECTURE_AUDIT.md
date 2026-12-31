# 可变边缘服务器数量（M）架构审计与最小改动记录

日期：2026-11-21（Asia/Shanghai, UTC+8）
仓库：`code/c0_r1_p0_20261103`
基线提交：`3166905`（分支 `exp/p16-a-n200-26001-20261120`）
本轮工作分支：`exp/grid-20261121`

本轮为**探索性诊断训练**，不是 P16 盲测，也不改变任何历史判定（P16 B 臂 FAIL、P14/P15、
t163u 25001–25020 FAIL、t178u 26001–26200 FAIL 全部保持不变）。

## 1. 问题

要求：检查现有 H-DAS 架构能否处理不同数量的边缘服务器；若支持，用**同一个** H-DAS 策略在
四种配置的训练回合中均衡采样；若不支持，不得悄悄改成四套独立策略。

## 2. 结论：现有架构**不支持**单一策略跨 M

原生观测与动作接口的宽度依赖 M（代码事实）：

| 接口 | 组成 | M=4, C=1 | M=8, C=1 |
|---|---|---|---|
| 观测 | `[i, e, tau, q] + power_gain[1..M] + cloud_load[1..C] + [pos, vel]` | 13 | 17 |
| 动作（Discrete） | `0=local, 1..M=edge, M+1..M+C=cloud` | 6 | 10 |
| 动作掩码 | 与动作同宽 | 6 | 10 |

证据位置：

- `onpolicy/envs/my/scenarios/simple_spread.py::observation`：
  `obs = [i,e,tau,q] + pg_list + cloud_load + [pos_x,pos_y,vel_x,vel_y]`，
  `pg_list` 长度 `len(world.servers_list)`。
- `onpolicy/envs/my/environment.py::__init__`：
  `spaces.Discrete(self.server_num + num_clouds + 1)`。
- `onpolicy/algorithms/r_mappo/algorithm/r_actor_critic.py`：
  `self._action_dim = action_space.n`；`self._cloud_load_idx = 4 + num_servers`。
- 论文自身也写明“Each learning-based method is retrained independently at every
  scale”（`paper/submission_source/H-DAS_Manuscript_Clean.tex`，5.3.5 资源面缩放实验），
  即原实现按 M 单独训练、单独评估。

因此，把 M=4 与 M=8 的回合直接混在**同一个**权重下训练，会在动作头维度、观测维度、
云动作索引与 EFT/上下文数组维度上同时失配。若不改接口而“四套独立策略”，则不满足
“同一 H-DAS 策略”的要求，本轮明确不采用该替代。

## 3. 最小改动（已实现、默认关闭、向后兼容）

设计原则：只在**环境边界**做定宽填充，`world/core/掩码/奖励/评估语义`全部保持原生 M。

1. `--max_servers MM`（默认 0 = 关闭）：
   - 观测在 power-gain 块之后补 `MM-M` 个 0，总宽固定为 `4+MM+C+4`；
   - 动作空间固定为 `Discrete(1+MM+C)`，幻影边缘槽永远 mask=0；
   - 云动作位置固定为 `MM+1`；
   - 环境入口把 padded one-hot 动作映射回原生动作后再交给 `core`。
2. `--train_grid_mix` + `--train_grid_balanced`：
   - 每个训练回合在四个 `(dag_num_tasks, num_servers)` 单元中采样一个；
   - `deadline_slack` 与 `dag_ratio` 固定为 C0 值（10 / 10），不引入 slack3；
   - 变更 M 时按 `simple_spread.make_world` 的同一规则重建边缘服务器列表
     （2–10 GHz 线性频率、id、队列对象、通信半径），位置仍由 `reset_world` 统一分配；
   - balanced 模式按 4 回合一块做无放回置换，保证每块四单元各一次（与已冻结的
     P16 balanced 采样器同一实现约定）。
3. `r_actor_critic._cloud_load_idx` 在填充模式下取 `4+MM`。
4. `actor_context.capture_actor_context` 的原生 `eft / placement_cost_feat / soft_dag /
   eft_fallback_action` 在返回前填充到 `1+MM+C`；幻影边缘槽对 EFT 先验恒为非法
   （NaN 或 0），且被掩码。

未改动：`core.py`、`execution_lifecycle.py`、`workflow_trace.py`、奖励、WSR/AMS/CDC
语义、确定性 argmax、冻结轨迹格式、既有 C0/slack3/ratio20/stress 结果。

`--max_servers 0` 时所有函数为恒等映射；`max_servers == num_servers` 时填充块为空，
因此与历史行为逐位一致（见第 4 节测试）。

## 4. 验证

`docs/grid_20261121/test_grid_interface.py`（CPU，无训练、不读历史评估数据）：

| 测试 | 内容 | 结果 |
|---|---|---|
| `pure_functions` | M∈{1,2,4,8} 的 obs/mask/action 填充与往返 | PASS |
| `legacy_parity_m4` | 关闭填充 vs `max_servers=4`，固定动作脚本 12 步的 obs/mask/reward 摘要 | 完全一致 |
| `padded_m8` | M=8 时 obs 宽 17、动作 10、掩码 10 | PASS |
| `grid_mix` | 9 次 reset 的单元序列按 4 块均衡；`world.num_servers` 与单元一致 | PASS |
| `padded_actor_context` | EFT 云槽落在 `MM+1`、幻影槽非法、fallback 重映射 | PASS |

证据：`evidence/grid_interface_tests.json`。

## 5. 已知限制（需在结论中如实标注）

- 填充后的观测包含 `MM-M` 个恒零槽，策略必须学会忽略；这是接口近似，不是原生可变维网络。
- 训练期 M 在回合间切换，critic 的区域数按 `--num_servers MM` 固定；M<MM 时部分区域为空
  （`-1` 槽），属于探索性设置，未做架构级自适应。
- 该改动只用于本轮探索；不改变论文既有“按 M 独立训练”的结论表述。
