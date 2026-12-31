# t178u 00:11 小时监控误报说明

记录时间：2026-11-21 Asia/Shanghai（UTC+8）。本文件只记录只读核对结论与命名规则，不改统计或评估代码。

## 判定

00:11 小时监控报“疑似故障 / 8 个确定性基线 absent”是**误报**，不是作业缺失，也不是新 attempt 失败。

真实情况：t178u attempt2 的 28 个新作业全部正常完整结束（`eval_status.pass_complete=true`，`failed=null`，28/28 `exit_code=0`），驱动终端 `EVAL_WRAPPER_EXIT 0`，结束于 **2026-11-20 23:54:04 Asia/Shanghai**。未重启任何 driver。

官方 6400 独立复算已按 430df62 固定索引（原 4 个完整 A_s1 + 新 28）完成，完整性通过，冻结统计判定为 **FAIL**（见 `T178U_FINAL_REPORT.md`）。该 FAIL 是对照冻结门槛的正式结果，与监控误报无关。

## 误报原因

冻结 `common.job_name(arm, seed, sc)`：

```
f"{arm}_s{seed}_{sc}" if seed else f"{arm}_{sc}"
```

heft / cloud_greedy 的 seed 为 0（假值），因此真实目录名为：

- `heft_C0`, `heft_slack3`, `heft_ratio20`, `heft_stress`
- `cloud_greedy_C0`, `cloud_greedy_slack3`, `cloud_greedy_ratio20`, `cloud_greedy_stress`

监控按硬编码 `heft_s0_*` / `cloud_greedy_s0_*` 计数，这 8 个错误名字在磁盘上本来就不存在（`ABSENT_AS_EXPECTED`），于是报 absent。

监控同时按 `A_s2` / `A_s3` / `A_s4` / `flat` / `madqn` 找到 20 个作业、4000 回合（20×200），正好漏掉上述 8 个已完成的确定性基线（8×200=1600）。`eval_status` 里 28 个作业均已列出且退出码为 0，与“无 worker / wrapper 已退出”同时成立，是因为评估已经在 23:54:04 正常结束，而不是中途崩溃。

这 8 个作业实际运行很快（约 69–114 秒），约在 2026-11-20 22:39–22:51 Asia/Shanghai 完成。

## 监控脚本本身

已在以下位置只读检索，**未找到**小时监控脚本源文件，因此无法就地修正某一份已落地的监控代码：

- 仓库 `docs/p16_balanced/t164u_a_n200/` 及 `docs/p16_balanced/`
- `D:\hdas_t164u`
- `C:\Users\Administrator\Documents`、`Desktop`
- Linux box `/home`、`/workspace`（此前检索无 t178 / `heft_s0` 监控命中）

仓库内偶尔出现的 `heft_s0` 字样属于更早的 t159u 扫描证据 / `SEED_SOURCES_COMPACT.json`，与本次 26001–26200 官方索引无关，未改。

纠正方式已写入本目录只读清单 `official_job_names.json`（32 个官方作业名与错误别名对照）以及只读核对脚本 `check_official_index.py`。以后监控必须使用冻结 `job_name` 或 `RESULT_INDEX.json` / 本清单，不得硬编码 `heft_s0_*`。未改 `stats.py`、官方 `evaluate`、冻结 `run_eval_32.py` / `common.py`。

## 未执行的动作

- 未因误报重启、新开或覆盖任何 driver。
- 未改 N / 模型 / 基线 / 输入 / 门槛。
- 未把 328 旧现场计入统计，未改封存 21001/23001、stash、tex 或其他项目。
