# P16 A 臂独立盲测方案冻结与回放账本登记规约 (P16_A_BLIND_PROTOCOL)

- **登记日期**：2026-11-19 (Asia/Shanghai)
- **基线提交**：`78d9c3c569338d4373b4b5545736199d26ec883d`
- **方案决策**：用户明确选定方案三（登记全新号段 `25001–25020` 作为本次 A 臂独立盲测输入；历史封存号段 `21001–21020` 与 `23001–23020` 继续严格物理封存）。

---

## 1. 实验性质与科学伦理声明 (Explicit Post-Hoc Disclaimer)

1. **事后验证性质**：本方案的模型选择**明确发生于 P16 开发评估结果揭晓之后**。
2. **历史判定绝对维持**：
   - P16 的 B 臂（四场景均衡抽样）开发门槛判定仍严格维持为 **FAIL**（综合 WSR 均值落后 A 臂 1.0245%，4 个种子无一胜出，仅 B3 胜出 HEFT）；
   - P14 与 P15 的历史 **FAIL** 判定完全保留；
   - 本次独立盲测为看到开发集结果后、针对表现更优的对照臂（A 臂）开展的新验证，**绝不得将本次实验表述或曲解为“P16 预注册通过”**。
3. **封存区间绝不破坏**：
   - `21001–21020`：继续物理封存；
   - `23001–23020`：继续物理封存；
   - 绝不打开、读取或使用上述封存区间的任何回放数据。

---

## 2. 25001–25020 号段纯洁性核查依据 (Zero-Taint Evidence)

在本次方案冻结前，已对工程代码库及全量数据资产完成位级扫描：
1. **代码与文档检索**：使用 `git grep -w "25001"` 及正则词边界检索全部源码、预注册、实验报告与脚本，结果为 0 匹配；
2. **数据磁盘检索**：在 `E:\project\504.74\HDAS_20261021\HDAS_20261021\data` 及其全部子目录（包括 `frozen_traces`、`revision_runs_20261024` 等）下递归扫描，未发现任何包含 `25001` 的目录或文件；
3. **训练流与历史日志审计**：P14/P15/P16 的所有历史训练、参数更新（`updates.jsonl`）、梯度校准及开发评估仅使用了 19xxx、20xxx、21xxx（生成器）、22xxx、24xxx，**25001–25020 从未被生成，从未被用于任何训练、调参或此前评估，纯洁度为 100%**。

---

## 3. 回放账本正式追加登记

| 评估号段 / 身份 | 状态与用途 | 封存与隔离规则 |
|---|---|---|
| **25001–25020** | **本次登记为 P16 A 臂事后独立盲测输入**。四场景各 20 回合，在方案冻结后一次性生成并锁定 SHA-256。全部 12 个评估对象（A 臂 4 种子 + 4 类对照基线）使用完全相同的一批输入。 | 本次盲测专用，不得挪作训练或调参。 |
| **21001–21020** | **历史 P14 封存盲测号段**。 | **继续严格物理封存**，不生成、不打开、不读取。 |
| **23001–23020** | **历史 P15 封存盲测号段**。 | **继续严格物理封存**，不生成、不打开、不读取。 |
| **24001–24020** | P16 开发评估输入。 | 已用开发块，P16 FAIL 判定维持。 |
| **20001–20020、22001–22020** | P14、P15 历史开发评估输入。 | 已用开发块，历史 FAIL 判定维持。 |

---

## 4. 候选模型检查点与基线版本绝对冻结

### 4.1 A 臂 4 个种子固定 8k 检查点 (冻结源：`train/A_s{seed}`)
全部 4 个训练种子（A1、A2、A3、A4）严格锁定在 `checkpoint_slots_8000`，每个检查点包含 31 个组件文件（actor 0–9, critic 0–9, vnrom 0–9, meta），关键代表组件 SHA-256 如下（全量清单与 ValueNorm 状态完全匹配 `actual_restart3/training_integrity.json`）：
- **A1 (`A_s1`)**:
  - `actor_agent0.pt`: `eade1b4d4b916257b16f8b2617c1753b9c80f7ca166c18ae5a282d4c762617fe`
  - `meta_controller.pt`: `a6bb10d57f01ac7f443b1317f5fa91a2c6ec883fbddb89c5088c76ddff311c85`
- **A2 (`A_s2`)**:
  - `actor_agent0.pt`: `98f98ec5bba3f07a1bbd8412613ef0dffb67cc14c6fb73d57f9cc0cba1619810`
  - `meta_controller.pt`: `3870bb78ee54cb8eefd2087593c6f1d8c1c49bf697ec89a81c4ee4204d0f6dc8`
- **A3 (`A_s3`)**:
  - `actor_agent0.pt`: `1ce376b53fe7776dc7c5d4fb1758f5539ee656b825cfca62985397457ef45864`
  - `meta_controller.pt`: `beff67da2b7a9cb8fae1f78fbb440026e680a6bdafa6a377b213143c7fe3524a`
- **A4 (`A_s4`)**:
  - `actor_agent0.pt`: `f8e5621371e72e19665bc7f4c02220f1df2159aa42a223f03b879a95780eb750`
  - `meta_controller.pt`: `ca8e1c667a149021e10fe3f32c694a9735d4ea81fa6ca52a73189a69ce73e8be`

### 4.2 对照基线版本与检查点 (冻结源：`BASELINE.json`)
- **HEFT (EFT-rule)**：确定性启发式规则，入口为 `tools/revision_experiment.py --baseline heft`；
- **Cloud-Greedy**：确定性基线规则，入口为 `tools/revision_experiment.py --baseline cloud_greedy`；
- **Flat-MAPPO**：冻结复用 P14 产物 `baselines/flat_s{1,2,3}` 最终 24k 检查点，对照门槛取三训练种子在盲测集上的最大值 $\max(\text{WSR}_w)$；
- **Adapted MADQN**：冻结复用 P14 产物 `baselines/madqn_s{1,2,3}` 最终 24k 检查点，对照门槛取三训练种子在盲测集上的最大值 $\max(\text{WSR}_w)$。

---

## 5. 输入生成、评估协议与计算口径

1. **输入生成规格**：
   - 调用工具：`tools/generate_workflow_traces.py --preset settingC --seed_start 25001 --seed_end 25020`；
   - 目标场景与参数：
     - `C0`: slack=10, tasks=8, ratio=10
     - `slack3`: slack=3, tasks=8, ratio=10
     - `ratio20`: slack=10, tasks=8, ratio=20
     - `stress`: slack=3, tasks=12, ratio=20
   - 生成后一次性锁定 4 场景 $\times$ 20 回合 = 80 个 JSON 轨迹的 SHA-256。
2. **评估执行规约**：
   - 严禁参数更新：推理阶段严格采用 `eval` 模式、`torch.no_grad()`、`argmax` 确定性动作解码；
   - 作业规模：12 个方法/种子（A1–A4, HEFT, Cloud-Greedy, Flat s1–s3, MADQN s1–s3） $\times$ 4 场景 = **48 个评估作业**，共计 960 个评估回合；
   - 并发限制：采用受控多进程驱动（最多 4 进程并发），设置单作业 1800 秒超时保护；
   - 严禁换种子、调参、改模型或挑选表现最好的单一 A 种子替代 4 种子结果。
3. **指标计算口径（预注册法定口径 A：宏平均 Macro-average）**：
   $$\text{WSR}_{\text{ep}} = \frac{\text{success}}{\text{admitted}}, \quad \text{WSR}_{\text{sc}} = \frac{1}{20}\sum_{i=1}^{20} \text{WSR}_{\text{ep}, i}, \quad \text{WSR}_w = \frac{1}{4}\sum_{sc}\text{WSR}_{\text{sc}}$$
   - A 臂整体表现以 4 个种子的算术均值 $\text{WSR}_{A, \text{mean}} = \frac{1}{4}\sum_{s=1}^4 \text{WSR}_{w, s}$ 计量；
   - 逐回合记录 AMS（以回合内已完成工作流 makespan 均值）与 CDC（以回合内已完成工作流 placement-based KB 均值）；
   - 工作流合并微平均（口径 B）仅作为辅助参考展示，并在报告中显式标注。

---

## 6. 原盲测验收标准 (预先冻结，不事后调整)

盲测验收必须在看到结果前固定以下三个核心门槛：

1. **逐种子胜出门槛**：
   - A 臂 4 个种子的 $\text{WSR}_w$ **各自都严格大于** 四条基线的对照值：
     - 规则基线 HEFT 的 $\text{WSR}_w$；
     - Cloud-Greedy 的 $\text{WSR}_w$；
     - Flat-MAPPO 三种子的最大值 $\max_{s\in\{1,2,3\}}\text{WSR}_{\text{Flat}, s}$；
     - Adapted MADQN 三种子的最大值 $\max_{s\in\{1,2,3\}}\text{WSR}_{\text{MADQN}, s}$。
2. **场景保护线门槛**：
   - 在 C0、slack3、ratio20、stress 四个场景的每一个场景上，A 臂 4 种子平均 WSR 相对 HEFT 规则的差值均满足：
     $$\Delta_{\text{sc}} = \text{WSR}_{A, \text{mean}, \text{sc}} - \text{WSR}_{\text{HEFT}, \text{sc}} \ge -2.0\%$$
3. **统计推断门槛（原盲测预先写明的分析方案）**：
   - 对四条基线分别计算「A 臂 4 种子平均 − 基线对照统计量」在每个 episode 上的四场景等权配对差；
   - 采用配对 Bootstrap（$B=10000$，固定随机数种子保证可复现），计算 95% 置信区间；
   - 经 **Holm-Bonferroni** 多重比较校正后，相对四条基线的区间下界必须**全部严格大于 0**。

---

**冻结承诺**：本协议在轨迹生成和评估运行前提交生效，全流程不根据盲测结果挑选种子、调整门槛或补跑。
