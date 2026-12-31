# t162u 驱动修复说明（授权修改，不虚称原哈希未变）

## 授权范围

仅修复评估驱动的清单读取/校验，并在正式入口增加预检。模型、配置、场景、输入、动作选择、指标与统计方案不变。`stats.py`、`common.py`、`generate_traces.py`、`independent_recompute.py`、`PROTOCOL.md`、`FREEZE_MANIFEST.json` 相对 e32230f 哈希保持不变。

## 文件哈希（必须重新记录）

| 文件 | 状态 | SHA256 |
|---|---|---|
| `run_eval_32.py` @ e32230f（旧，保留在 git 历史） | 被授权修改 | `0fb0ccc4224cee268a317c6de35c5b58658c9e4de3fdc8b12e3d6f43d207ac2c` |
| `run_eval_32.py` @ t162u 修复后 | 新哈希 | `2de32a1f50a55d6c06ec062c34c490dfaf88c94f73f555d5e0b2cc2f15713fc4` |

完整 diff 见 `run_eval_32.diff`。不能声称该文件哈希未变。

## 修复要点

1. **不再**读取训练 `complete.json["sha256"]`（该键不存在，正是 c68d76b 中断原因）。
2. A 臂校验三份清单：冻结/`training_integrity` 的 31 项 `sha256`、磁盘 8k 槽位 `*.pt`、训练 `checkpoint_sha256` 的 31 项交集；并单独核验 `models/training_state.pt` 与训练清单，确认它不在槽位内。
3. 缺文件或哈希错误给出具体路径与期望/实际哈希，而不是忽略校验或只改字段名。
4. 正式入口增加 `preflight` 模式：在启动任何评估子进程前检查 32 个作业路径、基线、场景/输入映射、依赖与启动命令、356ef87 的全部轨迹哈希、各模型必需文件，并对正式权重做 `torch.load`（不跑回合、不产性能结果）。
5. `run`/`eval` 会先跑预检，预检失败则退出且启动数保持 0。
6. 通过环境变量 `HDAS_T159U_INPUT` / `HDAS_T159U_OUTPUT` 把输入根与新输出根分开，拒绝写入两次保留现场。

## 负测试

`test_preflight_negative.py` 在非正式副本上验证（不改正式模型/轨迹）：

- 删除 `vnrom_agent0.pt`：预检失败，报 `missing required file: .../vnrom_agent0.pt`，`eval_subprocesses_started=0`。
- 翻转 `actor_agent0.pt` 一字节：预检失败，报 `hash mismatch: .../actor_agent0.pt expected=... actual=...`，启动数=0。

证据在 `negative_tests/`。
