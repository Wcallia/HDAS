# 冻结记录：2×2 探索性配置矩阵

冻结时间：2026-11-21（Asia/Shanghai，UTC+8），**在任何本轮训练/评估之前**。
实现提交：`b8b5355`（分支 `exp/grid-20261121`，仓库 `code/c0_r1_p0_20261103`）。
状态：EXPLORATORY / NOT BLIND。

## 1. 冻结内容

| 文件 | SHA-256 |
|---|---|
| `CONFIG_MATRIX.json` | `c16f4551aae299cb3a5d3c51710333299feb68fa71914da8c0de84426d6c03d8` |
| `C0_ACTUAL_EFFECTIVE_20261121.json` | `527401b30bb621830577ee00211637f1e8f6154353aefc60981fd54bb121cc65` |
| `configs/n8_M4.json` | `64a031f273a95ca7a6003775b14e591bf50dba98ddf6c0f37c4c93600cf23b6c` |
| `configs/n20_M4.json` | `9a84baea9f06eaaee6c5114e3bde76e625569488588b4aefab7aa3858b1824fe` |
| `configs/n8_M8.json` | `e51e9180450735540689637517128359a1f746de25f56d2cedd379d87f188b44` |
| `configs/n20_M8.json` | `a7395a7c974439254a250b06219e35db2983eb20cdeb6055c8ef66922fa6f2f0` |

完整代码/配置哈希清单：`SHA256SUMS.txt`（15 项）。
矩阵：

| cell | dag_num_tasks | num_servers | deadline_slack | dag_ratio |
|---|---|---|---|---|
| `n8_M4`（C0 基线格） | 8 | 4 | 10 | 10 |
| `n20_M4` | 20 | 4 | 10 | 10 |
| `n8_M8` | 8 | 8 | 10 | 10 |
| `n20_M8` | 20 | 8 | 10 | 10 |

统一接口：`--max_servers 8`（obs 17 维、动作 10、云动作索引 9）。
训练：4 个独立种子（1–4），每种子 32000 slots，四单元按 4 回合一块均衡，
固定预算、无早停。验证：冻结轨迹 `28001–28040`，每格 40 个输入块。

## 2. 冻结前的修正记录（诚实记录）

第一次生成矩阵时（同一提交 `b8b5355`），`derive_training_flags` 把
`--max_servers` 与其值 `8` 分开判断，导致值被去重逻辑吃掉，flags 中只剩
`--max_servers --train_grid_mix`。该问题在**任何训练开始之前**由
`verify_frozen_flags.py`/人工检查发现并修正：

- 修正位置：`docs/grid_20261121/freeze_configs.py` 的 flag 派生逻辑；
- 重新生成矩阵后 `SHA256SUMS.txt` 的哈希即为上表；
- 修正后 `evidence/frozen_flags_check.json` 验证解析结果为
  `num_env_steps=32000, num_servers=8, max_servers=8, obs_dim=17, action_dim=10,
   grid_mix=True, train_scenario_mix=False, deadline_slack=10, dag_ratio=10`，PASS。

**没有根据任何训练或评估结果修改配置。** 本轮后续出现的训练/评估结果不得反过来
修改上述矩阵。

## 3. 复现命令

```powershell
# 0) 冻结（已执行；如重跑会覆盖同目录文件）
D:\python\python.exe docs\grid_20261121\freeze_configs.py
# 1) 接口单元/一致性测试
D:\python\python.exe docs\grid_20261121\test_grid_interface.py
# 2) 冻结 flags 的构建校验
D:\python\python.exe docs\grid_20261121\verify_frozen_flags.py
# 3) 训练（种子 s、配置矩阵中 s 的 flags）
D:\python\python.exe tools\revision_experiment.py train --case full --seed s --steps 32000 `
  --device cuda --output docs\grid_20261121\runs\U_s{s} --env_flags "<matrix flags without prefix>"
```

运行环境（见 `ENVIRONMENT.md`）：`D:\python\python.exe` 3.10.9、torch 2.7.0+cu128、
CUDA 可用（RTX 5070 Ti 16 GB）、numpy 1.26.4、gym 0.26.2；`PYTHONPATH` 含仓库根、
`tools/` 与 `HDAS_20261021\.venv_hdas\Lib\site-packages`；`torch.set_num_threads(1)`。

## 4. 历史结果保护

本轮全部写入 `docs/grid_20261121/` 与独立运行目录；不覆盖、不改写
`data/revision_runs_20261024/` 下既有 C0、slack3、ratio20、stress 及 P16 评估记录。
`stash@{0}`、论文 tex、无关项目均不动。
