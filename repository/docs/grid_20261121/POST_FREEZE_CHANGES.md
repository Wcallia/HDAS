# 冻结后变更记录（仅评估/分析工具，不改变配置）

冻结提交：`9ea5f3f`（矩阵与哈希见 `FREEZE.md`）。
本轮训练启动后，为完成评估与分析，新增/修改了以下**非配置**文件：

| 提交 | 文件 | 变更 | 是否影响已冻结配置 |
|---|---|---|---|
| `26b870b` | `tools/revision_experiment.py` | 仅在 `--baseline` 的 summary 中把动作直方图宽度从固定 6 改为 `env.action_space[0].n` | 否（M=4 时 n=6，逐位不变；仅为让 M=8 基线不越界） |
| `26b870b` | `docs/grid_20261121/grid_eval.py` | 新增评估编排（准备隔离目录、调用官方 evaluate） | 否 |
| `26b870b` | `docs/grid_20261121/analyze_grid.py` | 新增汇总/统计/绘图 | 否 |
| `6e8ceaa` | `docs/grid_20261121/RUN_ROUND.ps1`、`evidence/environment.json` | 复算入口与环境记录 | 否 |

`tools/revision_experiment.py` 的 SHA-256：

- 冻结时（`SHA256SUMS.txt`）：`1d2f1efa29cd7b76e0a4fed1f7467254ea8a47562a748f432973c8cdbcea593f`
- 冻结后（当前，含上述 summary 宽度修复）：`5068b1d2d7394e0b82a41637071200c7ab3e39a452d48003aa26274f011f64bf`

评估入口在**训练**路径上未改（`train()` 未改动）；训练已经使用冻结时的 `train()`。
冻结 flags 的有效性仍由 `verify_frozen_flags.py` 在冻结后、训练前验证为 PASS
（`evidence/frozen_flags_check.json`）。

**结论：四份配置矩阵、参数值与哈希均未因训练/评估结果而修改。**
