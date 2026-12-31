# t163u 预检加载范围修复

依据 08b86d9 驱动与 6f8fd6e 预检失败记录。本次**只收窄预检 torch.load 范围**，不改正式评估入口、模型、输入、指标或统计脚本。

## 正式入口实际加载（证据）

`tools/check_critic_consistency.py` 的 `build()` 在解析 manifest flags 之前带有 `--use_meta_controller`。A 臂训练 `manifest.json` 的 `config.use_meta_controller=True`，且 flags 中**没有** `--no_meta_controller`；`config.model_dir` 为 `None`。因此 `evaluate()` 会创建 meta controller，且不会调用 `restore()`。

`tools/revision_experiment.py` `evaluate()`（约 437–443 行）：

```
trainer.policy.actor.load_state_dict(torch.load(models / f'actor_agent{aid}.pt', map_location=cli.device, weights_only=True))
if runner.meta_controller and not baseline:
    runner.meta_controller.network.load_state_dict(torch.load(models / 'meta_controller.pt', map_location=cli.device, weights_only=True))
```

A 与 Flat 的评估命令使用 `--device cuda`。Flat 的 flags 含 `--no_meta_controller`，故不加载 `meta_controller.pt`。双方都不加载 critic、`vnrom_*`（ValueNorm）或 `training_state.pt`。

MADQN 入口 `onpolicy/scripts/train/train_adapted_madqn_settingA.py` `evaluate_checkpoint`（约 133 行）：

```
state = torch.load(output / "models" / "madqn.pt", map_location=device, weights_only=True)
```

驱动对该臂使用 `--device cpu`。

EFT / Cloud-Greedy 无模型文件。

因此预检 **torch.load 抽查**仅针对：

| 臂 | 抽查文件 | map_location | weights_only |
|---|---|---|---|
| A1–A4 | `actor_agent0–9.pt` + `meta_controller.pt` | cuda | True |
| Flat (`flat_s1`) | `actor_agent0–9.pt` | cuda | True |
| MADQN (`madqn_s1`) | `madqn.pt` | cpu | True |

**不做**更宽松、不安全的反序列化，**不** `torch.load` `training_state.pt`。若 `weights_only=True` 失败，视为预检失败，不回退到 `weights_only=False`。

## 哈希校验范围（未收窄）

冻结清单全部文件仍逐项哈希校验，包括：A 臂 31 个 8k `*.pt`（actor/critic/meta/vnrom）及训练源 `models/training_state.pt`；Flat 的 31 项（含 `training_state.pt`）；MADQN 的 `madqn.pt`。

## 文件哈希（不得声称未变）

| 版本 | `run_eval_32.py` SHA256 |
|---|---|
| e32230f 原冻结 | `0fb0ccc4224cee268a317c6de35c5b58658c9e4de3fdc8b12e3d6f43d207ac2c` |
| 08b86d9 t162u | `2de32a1f50a55d6c06ec062c34c490dfaf88c94f73f555d5e0b2cc2f15713fc4` |
| t163u 本修复 | `352a47442c8a639a3911bd6b078baec73ed631136e75e91a315b743a2181215d` |

`stats.py` 等未授权文件相对 e32230f 不变。diff 见 `run_eval_32.diff`。

## 范围测试（非正式副本，正式文件未改）

`test_preflight_scope.py` 结果见 `scope_tests/SCOPE_TEST_SUMMARY.json`：

- Flat / A 在 `training_state.pt` 哈希正确时预检通过（exit 0），抽查名单不含该文件，启动数=0。
- Flat / A 翻转 `training_state.pt` 一字节：预检失败，报 `hash mismatch: .../training_state.pt expected=... actual=...`，启动数=0，仍未 load 该文件。
- A 翻转 `actor_agent0.pt`：仍被哈希拦截，启动数=0。
