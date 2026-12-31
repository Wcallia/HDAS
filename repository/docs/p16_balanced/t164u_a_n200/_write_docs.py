# -*- coding: utf-8 -*-
import json, hashlib, shutil, datetime
from pathlib import Path
from datetime import datetime, timezone, timedelta

DOC = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\code\c0_r1_p0_20261103\docs\p16_balanced\t164u_a_n200")
ROOT = DOC.parents[2]
SH = timezone(timedelta(hours=8))
NOW = datetime.now(SH).strftime("%Y-%m-%d %H:%M:%S")

old_fm = json.loads((DOC.parent/"t159u_a_independent"/"FREEZE_MANIFEST.json").read_text(encoding="utf-8"))
verify = json.loads((DOC/"evidence"/"MODEL_HASH_VERIFY.json").read_text(encoding="utf-8"))

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

# ---- FREEZE_MANIFEST (hashes of scripts filled after write) ----
# A/baseline sha copied from t159u (just verified on disk)
fm = {
    "title": "t164u P16 A-arm n=200 independent validation freeze",
    "time_asia_shanghai": NOW,
    "timezone": "Asia/Shanghai",
    "parent_commit": "ecce330c02fb8f21e7b96abf7444196dc78dfd9f",
    "experiment_identity": "New independent validation designed after seeing 25001-25020 FAIL. Not a P16 preregistered pass. Historical FAIL judgments unchanged.",
    "historical_judgments_unchanged": [
        "P16 B-arm FAIL",
        "P14 FAIL",
        "P15 FAIL",
        "t163u 25001-25020 A-arm independent validation FAIL",
    ],
    "not_acceptance_gates_this_round": [
        "each of four A seeds beats all baselines",
        "per-scene A-mean vs EFT >= -2pp",
        "bootstrap",
    ],
    "job_count": 32,
    "n_episodes": 200,
    "n_episode_records": 6400,
    "n_blocks": 200,
    "input_range": "26001-26200",
    "sealed_untouched": ["21001-21020", "23001-23020"],
    "excluded_used_range": "25001-25020",
    "output_root": r"D:\hdas_t164u\p16_a_independent_26001_20261120",
    "output_root_reason": "E: free space plus contemporaneous 189.21 writes cannot conservatively host 10x eval outputs; D: is existing local disk, not paid expansion.",
    "A_checkpoints": old_fm["A_checkpoints"],
    "baselines": old_fm["baselines"],
    "training_state_hash_only": {k: v for k,v in verify["training_state"].items() if v},
    "baseline_seed_selection": "Same frozen flat_s1 and madqn_s1 as t159u/t163u; not re-selected on 26001.",
    "action_selection": "deterministic_argmax; HEFT min-EFT, lowest action index on ties",
    "code_will_be_filled": True,
}
(DOC/"FREEZE_MANIFEST.json").write_text(json.dumps(fm, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")

scan = f'''# t164u：输入号段审计与登记（26001–26200）

- **时间**：{NOW} Asia/Shanghai
- **仓库**：`E:\\\\project\\\\504.74\\\\HDAS_20261021\\\\HDAS_20261021\\\\code\\\\c0_r1_p0_20261103`
- **HEAD 核验**：`ecce330c02fb8f21e7b96abf7444196dc78dfd9f`（与 t163u 最终提交一致），分支 `exp/p16-balanced-scenarios-20261117`。stash@{{0}} 只列出、未应用。
- **数据根**：`E:\\\\project\\\\504.74\\\\HDAS_20261021\\\\HDAS_20261021\\\\data`（含仓库内 `code/.../data` 镜像若存在）。未扫描无关项目 189.21。
- **封存**：未打开、未生成 21001–21020 与 23001–23020 的轨迹内容。扫描中 `skipped_sealed_dirs=0`（磁盘上不存在这些封存轨迹目录）。
- **方法**：复用 t159u 身份规则并改为**全号段提取**（不预先假定 26001 或任何候选可用）。身份字段：`test_seed` / `eval_seed_base` / `seed_start` / `seed_end` / `eval_seed` / `replay_seed` / `seed_base` / `train_seed` / `generator_seed` / `workflow_seed`；目录/文件名 `settingC_X-Y`、`test_seed_N`；账本/协议中的号段表。不对 `.pt`/`.npz` 等权重字节搜数字巧合。大于 50MB 的文本/jsonl 按行流式提取字段。

## 1. 命令、日志与体积

- 脚本：`docs/p16_balanced/t164u_a_n200/seed_inventory.py`
- 日志：`docs/p16_balanced/t164u_a_n200/evidence/seed_inventory.log`
- 终端：`C:\\\\Users\\\\Administrator\\\\terminals\\\\960554.txt`，exit 0，约 527790 ms（10:49:45–10:58:31 Asia/Shanghai）
- 元数据：文件 170220，目录 8910；二进制/媒体 61886 个、53.401 GiB（不搜内容）
- 身份走查：`scanned=108302`，`jsonl=72429`，`skipped_bin=61886`，`read_fail=0`，`inaccessible=[]`
- 大文件流式（字段命中均为 0）：`arch_v2/logit_probe.jsonl`（3,139,367 行）；三份 `t146u_trace.jsonl`（失败重放，种子 19001–19003）
- 完整证据：`evidence/SEED_INVENTORY.json`、`SEED_SOURCES_COMPACT.json`

## 2. 已证实占用（训练 / 调参生成器 / 评估）

账本与磁盘一致的主要评估块与生成器：

| 号段 | 身份 |
|---|---|
| 1–4 | A/B 训练种子 |
| 10001–10060 | 早期/主开发回放，已用 |
| 11001–11020、12001–12020 | V/A 封存 |
| 13001–13020、14001–14020 | 已用开发 |
| 15001–15060 | F 及扩展，封存（账本保留，未见轨迹） |
| 16001–16020 | EFO 预留禁用 |
| 17001–19020 | P11–P13 已用（含 18901–18904 校准生成器） |
| 19901–19904 | P14 β 校准生成器 |
| 20001–20020 | P14 已用开发评估 |
| 20021–20040 | **额外已用评估**：`optimization_runs_20261028/cloud_greedy_physical/evaluation_holdout20` 的 `test_seed` 20021–20040 |
| 21001–21020 | 封存盲测，未打开 |
| 21901–21904、**21911** | P15 校准生成器；21911 为 P15 validity 的 `generator_seed` |
| 22001–22020 | P15 已用开发评估 |
| 23001–23020 | 封存盲测，未打开 |
| 24001–24020 | P16 开发输入，磁盘已有 `settingC_24001-24020`（账本早期“未生成”行已被后续实际生成取代，以磁盘为准） |
| 25001–25020 | t163u A 臂独立验证，已用且 **FAIL**，不纳入本次 |
| 25931–25938 | t157u P15 快照梯度诊断**训练生成器**（账本正式登记并有诊断 JSON） |
| 26931 | training_signal_audit 采集的 `generator_seed` / 配置 `seed`（快照采集，非评估回放块） |

扫描器还曾把一些**文本跨段**扩成连续占用，需标明以免误伤：例如账本文字把 V 与 A 写成 `11001–12020`、已撤回的“14001–14060⊂S”叙述、协议里的 `1154-1155` 环境参数。这些不改变上表中的真实占用。`test_seed_13` 仅出现在分析脚本文本，不视为评估号段占用。

## 3. 登记

在 10000–39999 中核查连续 200 个未被上表占用的窗口。`26001` 与 `26200` 在身份源中**无记录**；git 跟踪文件对 `26001`/`26200`/`27001` 的词级检索为 0。PowerShell 历史中无该评估号段（命中均为无关 rs 位点或其他项目路径）。

**登记本次评估种子为 `26001–26200`**（四场景同一批 200 个种子，组成 200 个配对数据块）。理由：这是高于最高已用官方评估块 25001–25020、且高于诊断生成器 25931–25938 的第一条传统千号块起点，长度为 200；全量审计确认未被训练、调参或评估使用。不把 26931 这一枚审计生成器（位于 26200 之后）当成“整个 26xxx 不可用”的理由，但 **26931 本身保持已用，不进入本号段**。27001–27200 同样干净，但不是最靠近约定规则的窗口。不能、也没有在审计前假定 26001 可用。

25001–25020 不合并、不重用。封存号段不动。

## 4. 块间 PRNG 独立性（代码证据）

`onpolicy/envs/my/workflow_trace.py`（SHA256 `4cc42f9c10642ce07ca5f08775f3107f25e01ee0ee124aa7edde3743c89b0d3a`）与 `tools/generate_workflow_traces.py`（SHA256 `bdf40ef2f0707fc04458942e2608e4016d03b62378d6eae69b540f338378c40f`）：

每个 `test_seed` 独立构造：到达 `Random(test_seed+900000)`，DAG `DAGGenerator(seed=test_seed+0)`，偏好元数据 `Random(test_seed+700000)`，任务类型 `RandomState(test_seed+800000)`，mobility/channel/init_pos 为 `+600000/+500000/+400000`。评估循环对每个 test_seed 重新 `random.seed` / `np.random.seed` / `torch.manual_seed` / `env.seed`，并 `install_trace_replay`. 不是跨回合延续的单一全局流。

偏移最小间隔 100000，本号段内 |S−T|≤199，不同流不会因偏移撞车。同一种子四场景因 slack/tasks/ratio 相关，符合“块内可相关、200 块间独立生成”。26931 与 25931–25938 与本号段的差值也小于 100000 且种子本身不重叠，故不会与本号段流碰撞。已知限制不变：评估循环未对每个回合调用 `torch.cuda.manual_seed`；动作为 `deterministic_argmax`。本次不改生产路径。

## 5. 限制与判定

- 未对 53.4 GiB 权重做数字搜索。
- 未把无关项目 189.21 当作 H-DAS 账本。
- 扫描充分。登记 `26001–26200`。冻结提交之前不得生成该号段轨迹。
'''
(DOC/"SCAN_REPORT.md").write_text(scan, encoding="utf-8")

budget = f'''# t164u 预算与环境（冻结）

时间：{NOW} Asia/Shanghai。依据 t163u 官方 32×20 的原始日志与磁盘字节，按 10 倍回合外推，不在看到部分结果后降 N。

## 1. 上次实测（t163u，20 回合）

- 墙钟：2026-11-19 18:42:46–19:43:21 Asia/Shanghai，约 3635 s（≈60.6 min），`EVAL_WORKERS=4`。
- 作业耗时（秒，日志 `driver_eval.log`）：A 臂约 501–1172（最长 `A_s2_ratio20`=1172.1）；flat 122–239；heft/cloud_greedy/madqn 约 32–55。作业时间合计约 14495 s（≈4.0 h），与 4 并发、约 1 h 墙钟相符。
- 磁盘：`p16_a_independent_25001_20261119_t163u_eval1` 共 0.7613 GiB。其中 eval jsonl 539.88 MiB（随回合近似线性）、eval `.pt` 复制 224.72 MiB（按作业固定，不随 N 放大）、json 5.49 MiB、traces 80 个文件共 3.53 MiB、日志很小。生成四场景 20 种子的墙钟约数秒（t161u 日志时间戳集中在 18:12）。

## 2. 预定 32×200 = 6400 回合外推

- 生成：800 条轨迹，约 35 MiB；墙钟按 10 倍仍为分钟级。`TRACE_CAP_S=1800`。
- 评估墙钟：线性外推约 10 h（4 并发）；作业上限 `EVAL_JOB_CAP_S=28800`（8 h，覆盖最长 10×1172 s 再加余量）。作业 CPU/GPU 合计约 40 h。
- 磁盘：jsonl ≈ 5.40 GiB，`.pt` 复制仍 ≈ 0.22 GiB，traces ≈ 0.03 GiB，其它较小。点估计 ≈ 5.8–6.5 GiB；保守 2 倍约 11.6 GiB。另保留未完成/证据副本余量。
- 内存：主机约 47.12 GiB。上次 4 并发可完成。GPU：RTX 5070 Ti 16 GiB；A/flat 用 cuda，MADQN 用 cpu。

## 3. 实际剩余与其他项目

扫描时 E: 约 17.4–17.5 GiB 空闲，D: 162.29 GiB，C: 约 41 GiB。无关项目 `E:\\\\project\\\\189.21` 的 `analyze_all.py` 与 `round_train.py`（adc_cv、MRI-T2）在跑，输出目录当时约 8.5 GiB 且仍在增长（约 0.4 GiB/h 量级），GPU 利用率曾到 68%。不得干扰这些进程，不得占用其输出。

若把 11.6 GiB 保守占用、3 GiB 安全地板、以及 189.21 在十余小时评估中可能再写入的数 GiB 一并留在 E:，E: 余量不足。用户未授权付费扩容，但本机 D: 已有充足本地空间且可写。因此**本实验原始输出根目录定为**

`D:\\\\hdas_t164u\\\\p16_a_independent_26001_20261120`

并在数据树放置仅含路径说明的指针目录（非把被拒绝的根目录复制改道）。仓库文档仍写在原 repo。不降低 N。

## 4. 冻结的并发与恢复

- 评估并发：4。不在 189.21 仍占用 GPU 时启动 4 路 CUDA 评估；输入生成在 CPU 上，冻结通过后可以启动。若评估启动时 GPU 冲突仍在，提交环境缺口并等待，不改模型设备、不降 N、不用训练作业替代长评估。
- 技术中断：允许按记录在**作业级**恢复。启动前检查 `driver.lock` / PID、exit、已完成作业的 unique episode 与输入 hash。已完成作业跳过；失败作业不覆盖、不补跑；部分完成且无法可靠从回合中恢复的作业保留现场，提交缺口，不偷偷删改或换输入。禁止第二驱动。
- 禁止按结果挑种子/基线、改门槛、改 N 或早停。需要改模型、评估语义、生成规则或主分析时停止并报告。

## 5. 判定

预定规模在把输出放到 D:、并避免与 189.21 争用 GPU 的条件下可行。不因预算改 N。
'''
(DOC/"BUDGET.md").write_text(budget, encoding="utf-8")

protocol = f'''# t164u：P16 A 臂 200 评估种子独立验证协议（冻结）

- **实验身份**：在已经看到 25001–25020 独立验证 **FAIL** 之后新制定的验证。不得与旧 20 块数据合并，不得表述为 P16 原预注册通过。
- **历史判定不变**：t163u FAIL、P16 B 臂 FAIL、P14/P15 及此前全部历史判定保持不变。不改稿、不训练、不挑模型、不改 tex。stash@{{0}} 与无关项目 189.21 不动。
- **不再作为本次门槛**（仍可在最终报告中描述）：四个 A 种子各自超过全部基线；各场景相对 EFT 不低于 −2 个百分点。不引入新的主条件。本次**不包含 bootstrap**（旧补充bootstrap不自动成为必需，也不另设敏感性门槛）。
- **封存**：`21001–21020`、`23001–23020` 不生成、不打开、不读取。
- **父提交**：`ecce330c02fb8f21e7b96abf7444196dc78dfd9f`。

本文件与同目录脚本、扫描证据、预算、冻结清单必须在任何 `26001–26200` 轨迹生成或新结果查看之前提交。

## 1. 输入、模型与作业

- 输入：`26001–26200`，四场景各 200 回合，同批外生输入（审计见 `SCAN_REPORT.md`）。
- 评估对象：正式 A1–A4 固定 8k（含 ValueNorm 与 meta 的 31 个 `*.pt`）；EFT（`--baseline heft`）；Cloud-Greedy（非 legacy）；Flat-MAPPO **仅 flat_s1**；Adapted MADQN **仅 madqn_s1**。完整模型哈希与正式加载子集区分：inventory 核验 31 项（Flat 含清单中的 training_state 哈希）；官方 `evaluate()` 只加载 actors（A 另加 meta）`torch.load(..., weights_only=True)`；`training_state.pt` **只哈希、不加载**。
- 作业：8×4=**32**；逐回合记录 32×200=**6400**。
- 输出根：`D:\\\\hdas_t164u\\\\p16_a_independent_26001_20261120`（理由见 `BUDGET.md`）。不覆盖任何旧输出或冻结脚本。

## 2. 主指标

1. 回合 WSR = 按期成功数 / 接纳数（完整精度有理数）。
2. 场景 WSR = 该场景 **200** 个回合 WSR 等权平均。
3. 模型综合 = 四场景等权。
4. A 臂综合 = A1–A4 综合等权。

不得与工作流合并微平均混用。零接纳、缺失、无法复算：停止，记 **NOT_ASSESSABLE**，不得删回合或补值。

## 3. 通过条件（必须同时满足才记 PASS）

1. A 臂四种子平均综合 WSR **分别严格大于** 四条固定基线（完整精度）。
2. 下述四项单侧配对检验经 Holm 校正后的 p 值均 ≤ 0.05。
3. 预定 32 作业全部完成，模型、共同输入、逐回合记录与独立复算均通过核验。

性能可判定但未全满足：**FAIL**。数据不完整、输入不一致、统计前提无法核实、零方差、零接纳不可复算：**NOT_ASSESSABLE**。不得把技术缺失写成性能 FAIL。

## 4. 统计分析

同一评估种子在四场景中组成一个配对数据块。对每条基线：

`d_j = mean_4scenarios( mean_{{A1..A4}}(episode WSR_{{j,sc,A}}) − baseline episode WSR_{{j,sc}} )`

共 200 个差值，单侧单样本 t 检验，H1：mean(d)>0，**df=199**。上尾概率使用 `scipy.stats.t.sf`，并以 `t.logsf` 记录对数 p；极小 p 用科学计数/logp 表示，**不得显示为精确的 0**。四项 Holm 单调校正。报告平均差、原始及校正 p、单项双侧 95% t 区间（不是同时区间）、差值分布与前提。结论限定于这四个固定 A 检查点与固定基线在约定输入生成分布上的平均比较，**不能声称训练种子总体显著**。

方差为 0：统计条件 NOT_ASSESSABLE，看到结果后不得更换主检验。

实现：`stats.py`；合成测试：`test_stats_synthetic.py`（禁止访问评估数据）。独立复算：`independent_recompute.py`，不导入主聚合脚本。

## 5. 执行、预检与恢复

- 冻结提交之后才生成：四场景 `generate_workflow_traces.py --preset settingC --seed_start 26001 --seed_end 26200`，先写 SHA-256 再评估。
- 正式评估入口与上一轮相同（`revision_experiment.py evaluate`；MADQN 为 `train_adapted_madqn_settingA.py evaluate --device cpu`）。`--eval_episodes 200 --eval_seed_base 26001`。从训练 manifest 去掉 `--train_scenario_mix` / `--train_scenario_balanced` / `--eft_kl_beta`，加上场景 flags。
- 预生成官方预检使用 `--allow-pending-traces`，核验模型、32 个作业规格、字段与 training_state 只哈希，不启动评估、不重演旧的 training_state 加载错误。轨迹落盘后再做完整预检。负测试只在副本上改哈希或删文件；旧模型只读。
- 不训练、不调参、不换检查点；不按结果补跑、改门槛、改 N 或早停。
- 技术中断：作业级恢复，见 `BUDGET.md` 与 `run_eval_32.py` 的 lock / complete / failed / partial 分类。无法可靠恢复则提交缺口，不补值、不换输入、不丢回合。若需改模型、评估语义、生成规则或主分析：停止报告。

## 6. 交付

完整逐种子、逐场景 WSR 以及 AMS、CDC、迟到、失败、未完成，并给出 A 四种子平均。交付本冻结与审计、依赖与模型/输入哈希、逐回合与逐工作流记录、一致性核验、统计与复算脚本、原始日志、最终报告和 Git SHA。原始数据不必全部进入 git，但哈希清单与路径必须提交。不用 Canvas 代替仓库文件。
'''
(DOC/"PROTOCOL.md").write_text(protocol, encoding="utf-8")

# run_t164u.py
run = r'''#!/usr/bin/env python
"""t164u official entry wrapper.

Usage, from the repo root, only after the freeze commit:
  D:\\python\\python.exe -B -u docs/p16_balanced/t164u_a_n200/run_t164u.py preflight-models
  D:\\python\\python.exe -B -u docs/p16_balanced/t164u_a_n200/run_t164u.py generate
  D:\\python\\python.exe -B -u docs/p16_balanced/t164u_a_n200/run_t164u.py preflight
  D:\\python\\python.exe -B -u docs/p16_balanced/t164u_a_n200/run_t164u.py eval
  D:\\python\\python.exe -B -u docs/p16_balanced/t164u_a_n200/run_t164u.py recompute
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
HDAS = ROOT.parents[1]
VENV_SP = HDAS / ".venv_hdas" / "Lib" / "site-packages"
PYTHON = Path(r"D:\python\python.exe")
DRIVER = HERE / "run_eval_32.py"
GENERATE = HERE / "generate_traces.py"
RECOMPUTE = HERE / "independent_recompute.py"
OUT = Path(r"D:\hdas_t164u\p16_a_independent_26001_20261120")
POINTER = HDAS / "data" / "revision_runs_20261024" / "p16_a_independent_26001_20261120_t164u"
FROZEN_HEAD_REQUIRED = "WILL_FILL"


def apply_env() -> None:
    sys.path[:0] = [str(ROOT / "tools"), str(VENV_SP), str(ROOT), str(HERE)]
    parts = [str(ROOT), str(VENV_SP)]
    existing = os.environ.get("PYTHONPATH", "")
    if existing:
        parts.append(existing)
    os.environ["PYTHONPATH"] = os.pathsep.join(parts)
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("P1_SKIP_ROLLOUT_DUMP", "1")
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    for name in (
        "HDAS_DIAG", "HDAS_P10_DECISION_DIAG", "HDAS_LOCAL_MASK", "HDAS_DIAG_PERTURB",
        "HDAS_FIRST_INFEAS", "HDAS_TRAIN_MIX_LOG", "HDAS_TRAIN_DIAG",
    ):
        os.environ.pop(name, None)
    os.environ["HDAS_T164U_INPUT"] = str(OUT)
    os.environ["HDAS_T164U_OUTPUT"] = str(OUT)


def write_pointer() -> None:
    POINTER.mkdir(parents=True, exist_ok=True)
    (POINTER / "OUT_LOCATION.md").write_text(
        "t164u raw outputs live at:\\n\\n"
        f"`{OUT}`\\n\\n"
        "This pointer exists because E: conservative free space could not host the 10x run "
        "together with contemporaneous 189.21 writes. Do not treat this file as the evaluation data.\\n",
        encoding="utf-8",
    )


def _run(cmd, log=None) -> int:
    print("RUN", " ".join(cmd), flush=True)
    if log is None:
        return subprocess.run(cmd, cwd=str(ROOT), env=dict(os.environ)).returncode
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as fh:
        return subprocess.run(cmd, cwd=str(ROOT), env=dict(os.environ), stdout=fh, stderr=subprocess.STDOUT).returncode


def cmd_preflight_models() -> int:
    apply_env()
    write_pointer()
    OUT.mkdir(parents=True, exist_ok=True)
    report = OUT / "preflight_models.json"
    cmd = [str(PYTHON), "-B", "-u", str(DRIVER), "preflight", "--report", str(report), "--allow-pending-traces"]
    return _run(cmd)


def cmd_generate() -> int:
    apply_env()
    write_pointer()
    # refuse if traces already present with wrong identity; generate_traces itself refuses overwrite
    rc = _run([str(PYTHON), "-B", "-u", str(GENERATE)], log=OUT / "logs" / "driver_generate.log")
    if rc == 0:
        src = OUT / "trace_hashes.json"
        dst = HERE / "evidence" / "trace_hashes.json"
        if src.exists():
            shutil.copy2(src, dst)
            print("COPIED_TRACE_HASHES", dst, flush=True)
    return rc


def cmd_preflight() -> int:
    apply_env()
    report = OUT / "preflight.json"
    return _run([str(PYTHON), "-B", "-u", str(DRIVER), "preflight", "--report", str(report)])


def cmd_eval() -> int:
    apply_env()
    write_pointer()
    return _run([str(PYTHON), "-B", "-u", str(DRIVER), "run", "--report", str(OUT / "preflight.json")])


def cmd_recompute() -> int:
    apply_env()
    sys.path.insert(0, str(HERE))
    import independent_recompute
    print("RECOMPUTE_OUT", OUT, flush=True)
    independent_recompute.main()
    return 0


def main() -> int:
    modes = {
        "preflight-models": cmd_preflight_models,
        "generate": cmd_generate,
        "preflight": cmd_preflight,
        "eval": cmd_eval,
        "recompute": cmd_recompute,
    }
    if len(sys.argv) != 2 or sys.argv[1] not in modes:
        print(__doc__, file=sys.stderr)
        return 2
    return modes[sys.argv[1]]()


if __name__ == "__main__":
    raise SystemExit(main())
'''
(DOC/"run_t164u.py").write_text(run, encoding="utf-8")

# fill code hashes in manifest (after all core files exist)
core_files = [
    "common.py", "stats.py", "test_stats_synthetic.py", "generate_traces.py",
    "independent_recompute.py", "run_eval_32.py", "run_t164u.py",
    "PROTOCOL.md", "SCAN_REPORT.md", "BUDGET.md", "seed_inventory.py",
]
fm["code"] = {name: sha(DOC/name) for name in core_files if (DOC/name).exists()}
# also official generators
fm["code"]["tools/generate_workflow_traces.py"] = sha(ROOT/"tools"/"generate_workflow_traces.py")
fm["code"]["onpolicy/envs/my/workflow_trace.py"] = sha(ROOT/"onpolicy"/"envs"/"my"/"workflow_trace.py")
fm["code"]["tools/revision_experiment.py"] = sha(ROOT/"tools"/"revision_experiment.py")
fm["model_hash_verify"] = "evidence/MODEL_HASH_VERIFY.json"
fm["model_hash_mismatches"] = []
# drop placeholder
fm.pop("code_will_be_filled", None)
(DOC/"FREEZE_MANIFEST.json").write_text(json.dumps(fm, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
print("wrote docs and wrapper")
for n in core_files:
    print(n, (DOC/n).exists(), (DOC/n).stat().st_size if (DOC/n).exists() else None)

