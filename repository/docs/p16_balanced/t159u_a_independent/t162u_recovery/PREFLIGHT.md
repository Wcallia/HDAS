# t162u 正式预检结果（未通过，已停止）

时间（Asia/Shanghai）：2026-11-19 18:27:31–18:27:34 +08:00

- 入口：`docs/p16_balanced/t159u_a_independent/t162u_recovery/run_t162u.py preflight`
- 驱动修复提交：`08b86d92aabda896bfc245c8c992872c1a357de0`
- 新输出目录（未启动评估）：`E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024\p16_a_independent_25001_20261119_t162u_eval1`
- 已只读复制并核验 356ef87 的四场景轨迹（80 个 seed 文件 + 每场景 manifest）
- **预检判定：FAIL**。`eval_subprocesses_started = 0`。未创建 `eval/` 目录。未启动 32 作业。按授权立即停止，未扩大修改评估入口代码，未自动重试。

## 已通过的检查

- 32 个作业规格、场景/输入映射、启动命令模板、解释器与 `absl` 导入
- A1–A4 正式 8k 的 31 项哈希（冻结 / `training_integrity` / 磁盘 / 训练 `checkpoint_sha256` 交集）以及 `training_state.pt` 单独核验、ValueNorm `vnrom_*`、`slots.txt`
- `flat_s1` / `madqn_s1` 文件存在且与 `BASELINE.json` 哈希一致
- 输入 `trace_hashes.json` 与提交 356ef87 记录一致，磁盘 80 条轨迹哈希一致

## 唯一失败项

对 `flat_s1` 的 `training_state.pt` 做补充 `torch.load(..., weights_only=True)` 时出现 `UnpicklingError`：该文件含 `numpy.core.multiarray._reconstruct`，不是纯权重字典。预检辅助函数只对缺少 `weights_only` 参数的 `TypeError` 做了回退，未处理此错误。

`training_state.pt` **不是** A 臂 8k 评估加载文件，也不是 `revision_experiment.evaluate()` 显式加载的对象；它只出现在 Flat 基线的 31 项清单中。该失败发生在预检的加载抽查，而不是清单哈希校验（哈希本身已通过）。

按「预检不通过立即停、不扩大修复范围偷偷改入口评估代码」，本次不继续改驱动、不启动评估。若继续，需要另行授权把预检加载抽查限定为实际评估权重文件，或对受信任的本地 `training_state.pt` 使用适当的加载方式（不得把它写成性能结果，也不得改评估语义）。

机器可读全文：`PREFLIGHT_OFFICIAL.json` 与输出目录中的 `preflight.json`。

两次历史失败现场未覆盖。stash 与未授权冻结文件未改。B 臂 FAIL 与 21001/23001 封存不变。
