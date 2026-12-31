# 未跟踪草稿哈希勘误（保留原文件，不采用其错误哈希）

工作区仍保留未提交草稿，本验证**不删除、不覆盖、不采用**其中的错误检查点哈希：

- `docs/p16_balanced/recovery/P16_A_BLIND_PROTOCOL.md`
- `docs/p16_balanced/recovery/blind_common.py`
- `docs/p16_balanced/recovery/blind_driver.py`
- `docs/p16_balanced/recovery/blind_worker.py`

上述文件不是 t159u 冻结标准，也不得用于加载模型或生成 25001 输入。

正式依据是已跟踪的 `docs/p16_balanced/recovery/actual_restart3/training_integrity.json`，以及磁盘上正式 8k 目录的逐文件 SHA-256。核对结果（2026-11-19 Asia/Shanghai）：A1–A4 各 31 个 `.pt` 与完整性清单完全一致；目录中另有未列入清单的 `slots.txt`，评估只复制 `*.pt`，与 P16 开发评估路径相同。

## 草稿中的错误哈希（不得采用）

对照正式 `training_integrity.json` 与磁盘复算：

| 组件 | 未跟踪草稿记载 | 正式检查点（采用） |
|---|---|---|
| A1 `actor_agent0.pt` | `eade1b4d…762617fe` | 与正式一致 |
| A1 `meta_controller.pt` | `a6bb10d5…ff311c85` | 与正式一致 |
| A2 `actor_agent0.pt` | `98f98ec5…a1619810` | **错误**。正式为 `0a433592e314730435bbc41e3af8aaf31e10406dcfc4cbeffaa938f64df62e2f` |
| A2 `meta_controller.pt` | `3870bb78…4d0f6dc8` | **错误**。正式为 `1f9b458a02e929fcc03ccbb23a84ce9dc4834744040b3d85f63f345867cfe7f4` |
| A3 `actor_agent0.pt` | `1ce376b5…ef45864` | **错误**。正式为 `e1eeddb8c954e474ea17850c2e0935df76d2d838a4fb714c708e0654e4ca02de` |
| A3 `meta_controller.pt` | `beff67da…7fe3524a` | **错误**。正式为 `991c47d2e1d9e749969e429e1e912044428a6af9059e63b021947a4f299b971e` |
| A4 `actor_agent0.pt` | `f8e56213…80eb750` | **错误**。正式为 `39225306d1a76aeb133a6dd63629a58f59c177927b56d4ea7e943812ae589ec9` |
| A4 `meta_controller.pt` | `ca8e1c66…ce73e8be` | **错误**。正式为 `28a18993f38256158fd53f1ce4ccd5f59688a64abf7ab3a54b47057c158a562d` |

A1 两项碰巧与正式清单相符，不能据此采用草稿中其余错误项。全量 31 文件哈希以冻结清单为准。
