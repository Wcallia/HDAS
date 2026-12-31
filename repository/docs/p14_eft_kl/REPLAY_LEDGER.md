# REPLAY_LEDGER — P14 EFT-KL

时间：2026-11-12（Asia/Shanghai）。本账本与 `PREREG.md` 同时提交，早于任何新的开发评估结果，也早于本轮基线补训与 β 校准数据采集。

选取规则（事先写明，不依据任何评估成绩）：在 1xxxx/2xxxx 系列中，取高于当前已占用或已保留最高 20 号评估块的下一块作为本轮开发评估号段。P13 已用最高评估块为 19001–19020，故新开发块为 **20001–20020**。另指定一块从未占用的号段作为最终盲测封存号段 **21001–21020**（仅登记身份与封存规则；本轮不生成、不打开、不评估该号段上的任何轨迹）。β 校准使用训练生成器种子 **19901–19904**（非评估回放块），不得用于开发或盲测评估。

| 号段 | 状态 |
|------|------|
| 10001–10060 | 已用开发回放；禁用 |
| 11001–11020（V） | 封存；禁用 |
| 12001–12020（A） | 封存；禁用 |
| 13001–13020 | 已用；禁用 |
| 14001–14020 | P5/P9/P10 已用；禁用 |
| 15001–15020 / 15021–15060 | F 及扩展预留；封存；禁用 |
| 16001–16020 | EFO 预留，实验暂停；禁用 |
| 17001–17020 | P11 已用；禁用 |
| 18001–18020 | P12 已用开发评估；禁用 |
| 18901–18904 | P13 校准生成器种子；不得作开发验证集 |
| 19001–19020 | P13 已用开发评估；禁用。本轮有效性检查可只读使用已有冻结轨迹，不得当作新验证集，不得覆盖。 |
| **19901–19904** | **P14 β 校准训练生成器种子（本预注册登记）**。C0=19901，slack3=19902，ratio20=19903，stress=19904。训练生成器，非评估回放块。不得作开发或盲测验证集，不得用于按 WSR 选 β 或挑检查点。 |
| **20001–20020** | **P14 正式登记的开发评估号段（本预注册启用）**。提交本行时尚未生成轨迹、尚未评估。有效性通过且 β 已按预注册方法冻结后，生成 `frozen_traces/settingC_20001-20020` 并在其上评估五种方法；不得用于校准，不得覆盖既有轨迹。 |
| **21001–21020** | **P14 最终盲测封存号段（本预注册指定，仅登记身份）**。提交时不存在轨迹；本轮及开发门槛通过之前 **禁止生成、打开、读取、评估** 该号段上的任何输入。不得用于调参、选 β、选检查点或任何开发决策。即使开发门槛通过，也须另由独立解封流程、在 RICK 确认之后方可使用。 |
| S/T | 未分配；封存；禁用 |

未访问 A/V、15001–15020、16001–16020、S/T 或 21001–21020。EFO 继续暂停。不得把旧的未配对分数（论文主实验、P9 无轨迹三场景、C0-only 10041–10060 等）替代本轮同输入开发评估。

账本核对（本预注册提交前）：在代码仓 `docs/` 内检索 19901–19904、20001–20020、21001–21020，除将写入本文件与 PREREG 外无既有占用；`frozen_traces/` 下无对应目录。

# REPLAY_LEDGER amendment — 2026-11-13 (Asia/Shanghai)

This amendment is appended after the official 20001-20020 development evaluation. The original 2026-11-12 preregistration rows are not rewritten as if they had already been evaluated; their historical wording is preserved in `REPLAY_LEDGER.md`, and the status change is recorded here and in an explicit update line of that file.

- 19901-19904: unchanged. P14 beta-calibration training-generator seeds only.
- **20001-20020: USED.** P14 official development evaluation on frozen traces for all five methods, git 9a64fbc, beta=0.001. Independent recompute agrees with the frozen aggregator. Development gate **FAIL** (P14 seed 1 does not strictly exceed the EFT-rule control; slack3 4-seed mean (P14 - rule) = -2.012 pp, below -2 pp). Negative result kept. This block must not be reused for a later development decision or for calibrating a new beta.
- **21001-21020: still SEALED.** As of this amendment the range has never been generated, opened, read, or evaluated. It remains forbidden for any development decision and is not a P15 development set.
- Proposed future identities (not generated, not opened, not run): P15 calibration generator 21901-21904; P15 development 22001-22020; P15 sealed blind 23001-23020. See `P15_BETA_CALIBRATION_PROPOSAL.md`.

## P15 registration — 2026-11-13 (Asia/Shanghai)

Appended without deleting or rewriting the P14 rows above. Formal P15 ledger: `docs/p15_eft_kl/REPLAY_LEDGER.md`. The identities 21901-21904, 22001-22020, and 23001-23020 were only proposed, not registered or generated, in the earlier P14 amendment; they are formally registered now, before any P15 β measurement.

- 21901-21904: P15 β-calibration training-generator seeds (paired with P14 8k seeds 1-4). Not an eval replay.
- 22001-22020: P15 official development-eval range. Not generated at the time of this registration.
- 23001-23020: P15 sealed blind-test range. Identity only; not generated, not opened.
- 21001-21020 remains sealed and has still never been generated. It is not a P15 development or blind set.
- 20001-20020 remains a used P14 negative development result and will not be reused to choose β or to decide P15.
