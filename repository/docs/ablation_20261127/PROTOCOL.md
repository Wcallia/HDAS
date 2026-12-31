# 新代码组件消融实验预注册协议 (ablation_20261127)

日期：2026-11-27
工作区仓库：`code/c0_r1_p0_20261103`
数据输出根：`data/revision_runs_20261024/ablation_20261127`

## 1. 实验目的与回应目标
直接回应二审审稿人 R2.3（“去掉 GRC、DAG 编码或 LSTM 后，性能不降反升，架构组件贡献不成立”）。
在当前已修复并确认 PASS 的新代码框架（`c0_r1` 物理守恒协议 + 固定 EFT 先验 $\lambda=6.9783$ + KL 正则 $\beta=0.0205$ + 统一 `--max_servers 8` 定宽掩码接口）下，开展**单因素受控组件消融实验**。

## 2. 实验臂（均 4 个独立训练种子 1, 2, 3, 4；固定 32,000 环境槽）
1. **`full`（完整 H-DAS 基线锚点）**：直接无损复用已冻结的 `docs/grid_20261121/runs/U_s1..U_s4` 检查点（100% 保持原权重不变，不重训）。
2. **`no_gnn`（移除 DAG 图注意力编码与门控融合）**：与 `U_s1..U_s4` 完全相同的 flags，仅附加 `--no_gnn_fusion`（Actor 参数量由 190,743 降至 48,663）。
3. **`no_temporal`（移除时序循环编码器 RNN/GRU）**：与 `U_s1..U_s4` 完全相同的 flags，仅附加 `--no_temporal_encoder`（Actor 参数量降至 165,655，Critic 降至 126,763）。
4. **`no_grc`（移除层级区域 Critic GRC）**：与 `U_s1..U_s4` 完全相同的 flags，仅附加 `--no_hierarchical_critic`（使用标准中心化 `R_Critic` 替代 `HierarchicalCritic`，Critic 参数量由 151,851 降至 47,395）。

## 3. 训练与隔离评估协议
- **训练协议**：严格继承 `docs/grid_20261121/CONFIG_MATRIX.json` 的 C0 2×2 混合均衡训练流（`--train_grid_mix --train_grid_balanced --num_servers 8 --max_servers 8`），每种子 32,000 slots，160 次 PPO 更新，固定取最终 32k 权重；不早停、不挑种子、不按验证结果改超参数。
- **测试输入与隔离**：生成全新的 100 个独立测试输入块（种子 `34001–34100`），覆盖 `n8` 与 `n20` 两组轨迹（事前核查确认与历史所有已用种子 `10001–33200` 交集为空）。
- **评估矩阵**：先重点评估无饱和天花板的大任务两格 `n20_M4` 和 `n20_M8`（若有余力可补齐 `n8_M4`、`n8_M8` 形成全四格对照）。所有实验臂在同一输入块上采用官方 `revision_experiment.py evaluate` 确定性 `argmax` 推理。
- **配对统计规则**：以每个输入块（$N=100, df=99$）为统计单元，分别计算 4 个种子的等权均值，比较 `Full H-DAS minus Ablated Arm` 的 macro WSR 差值（单位：pp；正值表示完整版优于消融版，即被移除组件具有正向贡献），报告均值差、样本标准差、双侧 95% $t$ 区间、W/T/L 及 Holm 校正单侧 $p$ 值，并同时报告 pooled WSR、AMS 与 CDC 权衡。
