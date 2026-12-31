# t163u 正式预检结果（通过）

时间（Asia/Shanghai）：2026-11-19 18:42:12–18:42:16 +08:00

- 修复提交：`bc53b7a77d75537cfe07346914fd46f80e63a58b`（2026-11-19 18:42:06 +08:00）
- 入口：`docs/p16_balanced/t159u_a_independent/t163u_recovery/run_t163u.py preflight`
- 新输出目录：`E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024\p16_a_independent_25001_20261119_t163u_eval1`
- 轨迹来源：t161u recover1 只读复制，与 356ef87 `trace_hashes.json` 一致（80 条 seed + 4 个 manifest）
- 判定：**PASS**。errors=0，`eval_subprocesses_started=0`，未创建 `eval/`。
- 未写入 t161 / t162 失败或预检输出目录。

## 抽查对象（正式入口加载设置）

共 55 次 `torch.load(..., weights_only=True)`，全部成功。名单不含 `training_state.pt`、critic、`vnrom_*`。

| 臂 | 次数 | 文件 | map_location |
|---|---:|---|---|
| A1–A4 | 44（每种子 11） | `actor_agent0–9.pt`, `meta_controller.pt` | cuda |
| flat_s1 | 10 | `actor_agent0–9.pt` | cuda |
| madqn_s1 | 1 | `madqn.pt` | cpu |

入口证据见 `PREFLIGHT_SCOPE.md`。冻结清单哈希仍覆盖全部文件（含 Flat/A 的 `training_state.pt`）。机器可读全文：`PREFLIGHT_OFFICIAL.json`。
