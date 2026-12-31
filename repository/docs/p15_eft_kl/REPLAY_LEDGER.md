# REPLAY_LEDGER — P15 EFT-KL β

时间：2026-11-13（Asia/Shanghai）。本账本与 `PREREG.md`、`CALIBRATION_SPEC.md` 同时提交，早于任何 P15 β 测量、有效性检查、8k 训练或 22001–22020 轨迹。

P14 账本（`docs/p14_eft_kl/REPLAY_LEDGER.md`）及其 2026-11-13 修订保持原样，本文件不删除、不改写其中的历史行。本轮只**追加登记**下列号段。选取规则（事先写明，不依据任何评估成绩）：在已占用或已保留的最高 20 号评估块之上取下一块作为新的开发评估号段。P14 已用开发块为 20001–20020，P14 已保留但从未解封的盲测块为 21001–21020，故新开发块为 **22001–22020**。另指定从未占用的 **23001–23020** 为 P15 最终盲测封存号段（仅登记身份）。β 校准使用训练生成器种子 **21901–21904**（非评估回放块）。21001–21020 继续封存，不作 P15 开发或盲测集。

提交前核对：在 `docs/` 与 `data/revision_runs_20261024/`（含 `frozen_traces/`）检索 21901–21904、22001–22020、23001–23020，除 P14 提案文字外无轨迹、无评估、无采集；`frozen_traces/` 下无对应目录；21001–21020 仍不存在轨迹。

| 号段 | 状态 |
|------|------|
| 10001–10060 及此前已用/封存块（A/V/S/T/F、15001–15020、EFO 16001–16020、17001–19020 等） | 维持 P14 账本；本轮不访问 |
| 19901–19904 | P14 β 校准生成器种子；不得作 P15 校准或验证集 |
| 20001–20020 | P14 已用开发评估（门槛未过）；不得复用作 P15 开发决策或选 β |
| 21001–21020 | P14 封存盲测；仍未生成；本轮继续禁止生成、打开、读取、评估 |
| **21901–21904** | **P15 β 校准训练生成器种子（本预注册登记）**。配对：21901↔P14 8k 种子 1，21902↔种子 2，21903↔种子 3，21904↔种子 4。训练生成器，非评估回放块。不得作开发或盲测验证集，不得用于按 WSR 选 β。 |
| **22001–22020** | **P15 正式登记的开发评估号段（本预注册启用）**。提交本行时尚未生成轨迹、尚未评估。有效性通过且 β 已按预注册方法冻结后，生成四场景冻结轨迹并在其上评估五种方法；不得用于校准，不得覆盖既有轨迹。 |
| **23001–23020** | **P15 最终盲测封存号段（本预注册指定，仅登记身份）**。提交时不存在轨迹；开发门槛通过之前禁止生成、打开、读取、评估。不得用于调参、选 β、选检查点或任何开发决策。即使开发门槛通过，也须另由独立解封流程、在 RICK 确认之后方可使用。不得用 21001–21020 替代本号段。 |

未访问 A/V、15001–15020、16001–16020、S/T、21001–21020 或 23001–23020。EFO 继续暂停。

## Amendment — 21901-21904 used for beta calibration — 2026-11-13 (Asia/Shanghai)

Appended after the official P15 beta calibration. Historical registration rows above are not rewritten.

- **21901-21904: USED** as P15 training-generator seeds for beta calibration only (pairing 21901 with P14 8k seed 1, ..., 21904 with seed 4). 200 CPU slots per checkpoint, no parameter update, official P14 8k weights copied and never written back. Script `docs/p15_eft_kl/calibrate_p15_beta.py` at git 6d20881. Result: 40/40 minibatches valid, r = median(g_KL/g_PPO) = 4.869223198306019, beta = 0.1/r = 0.020537156734731235, inside [1e-4, 1e2], no clamp. See CALIBRATION_RESULT.md. These seeds are not an evaluation replay and were not used to choose beta from WSR. No frozen_traces directories were created for 21901-21904.
- **22001-22020:** still not generated; still reserved for P15 development evaluation after validity and 8k.
- **23001-23020:** still sealed; never generated, opened, read, or evaluated.
- **21001-21020:** still sealed; never generated.

## Amendment — 22001-22020 used; development gate FAIL — 2026-11-13 (Asia/Shanghai)

Appended after the official 22001-22020 development evaluation. Historical registration rows above are not rewritten.

- **22001-22020: USED.** P15 official development evaluation on frozen traces for all five methods (12 arms x 4 scenarios = 48 jobs), eval scripts frozen at git 8028ffc, beta=0.020537156734731235. Independent recompute (does not import the aggregator) agrees with the official gate values exactly. Development gate **FAIL** (P15 seeds 1, 2 and 4 do not strictly exceed the EFT-rule control; scenario protection holds, lowest slack3 4-seed mean (P15 - rule) = -1.198 pp). Negative result kept. This block must not be reused to choose beta, pick seeds, change gates, or make a later development decision.
- **23001-23020: still SEALED.** Never generated, opened, read, or evaluated. Not unsealed.
- **21001-21020: still SEALED.** Never generated, opened, read, or evaluated. Not a P15 development or blind set.
- 21901-21904 remain used for P15 beta calibration only (training generators, no frozen_traces).
- 20001-20020 remains the used P14 negative development result and was not reused.

## Amendment — t157u snapshot diagnosis generators 25931-25938; 22001 reused read-only for P14 pairing — 2026-11-16 (Asia/Shanghai)

Appended before any t157u P14-on-22001 evaluation or gradient measurement. Historical registration rows above are not rewritten.

- **21001-21020: still SEALED.** Never generated, opened, read, or evaluated. This round does not touch them.
- **23001-23020: still SEALED.** Never generated, opened, read, or evaluated. This round does not touch them.
- **22001-22020: USED (read-only reuse of existing frozen traces).** Already the official P15 development-eval block (gate FAIL, kept negative). t157u does not regenerate traces and does not re-evaluate P15 or baselines. It only evaluates frozen P14 8k checkpoints on the existing four-scenario 22001-22020 inputs, writing a new directory `p15_p14_paired_20261116/evals_p14_8k_22001/`. This is a development pairing analysis and does not rewrite the P14 or P15 historical gates. The block is still not to be used to choose beta.
- **21901-21904:** unchanged; remain used for P15 beta calibration only.
- **19901-19904 / 20001-20020:** unchanged; not reused.
- **25931-25938: REGISTERED as t157u training-generator seeds for the P15 snapshot gradient diagnosis only.** Pairing (frozen in `GRADIENT_DIAGNOSIS_SPEC.md` before measurement): 25931↔P15 seed 1 at 2k, 25932↔seed 2 at 2k, 25933↔seed 3 at 2k, 25934↔seed 4 at 2k, 25935↔seed 1 at 8k, 25936↔seed 2 at 8k, 25937↔seed 3 at 8k, 25938↔seed 4 at 8k. Training generators, not an evaluation replay, not a development or blind set. 200 CPU slots, copies only, no parameter update, no official checkpoint write. Not to be used to choose or change beta, and not a substitute for 21001-21020 or 23001-23020. No `frozen_traces` directories will be created for these seeds.
