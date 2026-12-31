# H-DAS 综合核心实验包（含六场景主包 + 新代码组件消融，2026-11-27）

本版完整保留 2026-11-26 六场景核心包全部 117,755 个已校验实验证据，并正式并入 `ablation_20261127`（新代码框架下的受控组件消融实验：12 个 32k 训练检查点、100 个全新独立测试输入块 `34001–34100`、32 个评估目录共 3,200 回合与独立复算统计）。

## 场景、批次与结果入口

| 组别 / 批次 | 输入区间 | 核心性质与判定 | 报告链接 |
|---|---|---|---|
| 原始确认 (`original_t178u`) | 26001–26200 | 独立确认；原完整四场景总体 FAIL 保留（包内保留 `ratio20` 与 `stress` 补充呈现） | [T178U_FINAL_REPORT.md](repository/docs/p16_balanced/t164u_a_n200/T178U_FINAL_REPORT.md) |
| 规模探索 (`grid_20261121`) | 28001–28040 | 探索性（不与确认输入合并） | [REPORT.md](repository/docs/grid_20261121/REPORT.md) |
| 规模确认 (`grid_confirm_20261124`) | 32001–32200 | 固定模型 2×2 独立确认；四场景等权主判定 **PASS** | [REPORT.md](repository/docs/grid_confirm_20261124/REPORT.md) |
| **新代码组件消融 (`ablation_20261127`)** | **34001–34100** | **`n20_M4`/`n20_M8` 100 块单因素受控消融（`full` vs `no_gnn`/`no_temporal`/`no_grc`），复算 0 失配** | [REPORT.md](repository/docs/ablation_20261127/REPORT.md) |

## 新并入组件消融核心发现（2026-11-27）
- 完整版 `full`（`U_s1`–`U_s4`）在两格取得最低跨种子标准差（`0.46%`、`0.37%`）；
- 移除时序编码器（`no_temporal`）使完成工作流平均完工时间（AMS）显著延长 `+0.081 s`（$p = 1.69\times 10^{-4}$）；
- 在强固定 EFT 先验（$\lambda \approx 6.98$）主导下，移除 GNN 与 GRC 未造成 WSR 显著下降；轻量版 `no_gnn` 在 `n20_M8` 上 WSR 反超完整版 `+0.813 pp`（96.71% vs 95.89%）。

## 校验方式
- `python VERIFY_PACKAGE.py HDAS_CORE_EXPERIMENTS_20261127.zip`
- 全包成员清单与逐文件 SHA-256 见 `MANIFEST.json`、`SHA256SUMS.txt` 与 `SOURCE_MAP.csv`。
