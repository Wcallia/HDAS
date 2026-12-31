# t162u 清单路径、字段与范围审计

失败命令读取的不是输出目录里的副本，而是 **A 臂训练源** 的 `complete.json`。
冻结脚本 `run_eval_32.py`（e32230f，SHA256 `0fb0ccc4224cee268a317c6de35c5b58658c9e4de3fdc8b12e3d6f43d207ac2c`）第 49 行：

```
src = a_source(seed) if arm == "A" else baseline_source(arm, seed)
models = a_checkpoint(seed) if arm == "A" else baseline_models(arm, seed)
original = sha256_tree_pt(models)
if arm == "A":
    expected = load(src / "complete.json")["sha256"]
```

对 A_s1（最先提交的四个作业之一），实际路径为：

| 角色 | 路径 | 键/范围 |
|---|---|---|
| 训练源 `src` | `E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024\p16_balanced_20261117\train\A_s1` | `complete.json` |
| 训练清单 | 同上 `/complete.json` | 顶层键：`seconds`, `steps`, `meta_max_parameter_delta`, **`checkpoint_sha256`**（**无** `sha256` 键）。`checkpoint_sha256` 有 **32** 项。 |
| 正式 8k 槽位 `models` | 同上 `/models/checkpoint_slots_8000` | 31 个 `*.pt` + `slots.txt`（内容 `8000`）。**不含** `training_state.pt`。 |
| 外层正式清单 | `training_integrity.json` 候选 `arm=A, seed=s, slots=8000` 的 **`sha256`**（31 项）；与 `FREEZE_MANIFEST.json` `A_checkpoints.A_s{s}.sha256` 一致 | 31 项 |
| 多出的一项 | `...\train\A_s{s}\models\training_state.pt`（槽位目录的上一级 `models/`，约 23 MiB） | 仅出现在训练 `checkpoint_sha256` 中 |

A_s2、A_s3、A_s4 结构相同，路径仅种子目录不同。四种子上均已逐文件核验：

- 磁盘 31 个 `*.pt` SHA256 = 冻结清单 = `training_integrity` 的 31 项 `sha256`。
- 训练 `checkpoint_sha256` 去掉 `training_state.pt` 后的 31 项与上述完全一致。
- `models/training_state.pt` 存在，哈希等于训练清单中该键，且不在 8k 槽位内。
- ValueNorm 文件名为 `vnrom_agent0.pt`–`vnrom_agent9.pt`（历史拼写），四种子均存在、各 2254 字节，哈希与正式 31 项清单一致。

## 评估实际加载

`tools/revision_experiment.py` 的 `evaluate()` 在 `model_dir` 为空时（A 臂训练 `manifest.json` flags 不含 `--model_dir`）**不会**调用 `base_runner.restore()`。它显式加载：

- `actor_agent0.pt`–`actor_agent9.pt`
- `meta_controller.pt`

`restore()` 若被调用还会加载全部 critic 与 `vnrom_*`（ValueNorm）。即使本入口当前不走 `restore()`，正式 8k 检查点身份仍以冻结的 **31 个 `*.pt`** 为准（含 critic 与 ValueNorm），驱动继续复制并核验全部 31 项。`training_state.pt` 为训练优化器/RNG 状态，评估加载路径不使用，也不复制进 8k 槽位；驱动另行核验其存在与训练清单哈希，但不把它纳入 31 项官方评估哈希比较。

评估子进程读的是输出目录里驱动写出的 `complete.json`（键为 `checkpoint_sha256`，值为这 31 项），与 `dest/models/*.pt` 比较。这一点原来就是对的，本次未改。

## 基线

- `flat_s1`：`BASELINE.json` 的 `sha256` 为 31 项（10 actor + 10 critic + 10 vnrom + **`training_state.pt`**，无 meta）。磁盘一致。其训练 `complete.json` 使用 `checkpoint_sha256`（同样 31 项），与 BASELINE 一致。
- `madqn_s1`：仅 `madqn.pt`，与 BASELINE 一致。其 `complete.json` 是训练日志、无哈希键，以 BASELINE/磁盘为准。
- EFT / Cloud-Greedy：无模型文件。

## 未改动的原始清单与现场

原始训练 `complete.json`、`training_integrity.json`、`FREEZE_MANIFEST.json`、两次失败现场均未改写。轨迹仍是 356ef87 记录的 80 个 `test_seed_*.json`（外加每场景 `manifest.json`，磁盘与提交一致）。
