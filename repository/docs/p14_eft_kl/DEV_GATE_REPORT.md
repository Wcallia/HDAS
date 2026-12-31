# P14 development-gate report (20001-20020)

Time: 2026-11-13 (Asia/Shanghai). Branch `feat/p14-eft-kl-20261112`. Frozen eval/aggregate scripts remain `9a64fbc`. Frozen beta = 0.001 from `5787e4e`. Prereg `f9c9404` was not changed. Blind range 21001-21020 was not generated or opened. Paper tex was not edited. `stash@{0}` was not touched. Official P14 8k checkpoints were not modified.

This report records a **negative** development-gate result. Beta is not recalibrated here and is not treated as an erratum of P14.

## Resume and job completeness

On 2026-11-12 19:05:36 Asia/Shanghai the first 20001 eval driver was stopped under a hold, mid-job, while `p14_s1_ratio20` had written 4/20 episodes and no `summary.json`. All pause files were kept, including `logs/eval_20001/HOLD.txt`. The incomplete directory was moved, not deleted, to

`evals_8k_20001/_preserved_pause/p14_s1_ratio20_killed_partial_20261112_190536`

It cannot be reliably resumed mid-sequence, so it was **not** used as the official arm. The official `p14_s1_ratio20` is a fresh full 20-episode rerun started at 2026-11-13 10:31:19 in a new empty `evals_8k_20001/p14_s1_ratio20`. The killed log was snapshotted before the frozen script reopened `eval_p14_s1_ratio20.log` in write mode.

The same frozen driver `docs/p14_eft_kl/run_eval_20001.py` at `9a64fbc` was used unchanged. Existing complete arms (EFT rule, Cloud-Greedy, `p14_s1_C0`, `p14_s1_slack3`) were skipped. Already-frozen 20001-20020 traces were reused, not regenerated. 21001-21020 was not touched.

All 48 official jobs finished with driver `pass=True` at 2026-11-13 12:00:20 Asia/Shanghai, git `9a64fbc`. The frozen aggregator then exited 5 (gate fail). No eval job failed; there are no missing or incomplete official arms.

Independent audit: every official arm has 20 unique test seeds 20001-20020, zero duplicate test seeds, and 20 `actions_seed*.jsonl` files.

Input digest equality holds on all four scenarios (12 arms, 20 episodes): workflow digests and exo trail hashes are identical across arms for every test seed (`wf_diff=0`, `exo_diff=0`, `exo_missing=0`).

Independent recompute of per-episode WSR as success/admitted matches official episode WSR (A=B) on every episode.

## Official metric and controls (prereg f9c9404, script 9a64fbc)

Primary metric: official per-episode WSR (summary percent / 100), `WSR_w = 0.25 * sum` of the four scenario means (C0, slack3, ratio20, stress).

Control values (not retuned):

- EFT placement rule: deterministic single `WSR_w = 0.6436486215966547`
- Cloud-Greedy: deterministic single `WSR_w = 0.3475675392704729`
- Flat-MAPPO: max over seeds 1-3, seed 1, `WSR_w = 0.48863714787861284`
- Adapted MADQN: max over seeds 1-3, seed 1, `WSR_w = 0.4300511236293096`

Gate: each of P14 seeds 1-4 must strictly exceed all four control values, AND every scenario's 4-seed mean (P14 - EFT rule) must be >= -2 percentage points.

The frozen aggregator (`aggregate_p14_20001.py` at 9a64fbc) and the independent recompute (`independent_recompute_p14_20001.py`, which does not import the aggregator) agree to exact float equality on every control, every P14 `WSR_w`, every scenario-protection number, and both gate clauses.

## P14 per-seed WSR_w and paired differences

- Seed 1: `WSR_w = 0.6251354477677838`. vs rule **-1.851 pp**, greedy +27.757 pp, Flat +13.650 pp, MADQN +19.508 pp. Beats all four controls: **NO** (fails only vs the EFT rule).
- Seed 2: `WSR_w = 0.6562505383174803`. vs rule +1.260 pp, greedy +30.868 pp, Flat +16.761 pp, MADQN +22.620 pp. Beats all four: YES.
- Seed 3: `WSR_w = 0.6574542683843019`. vs rule +1.381 pp, greedy +30.989 pp, Flat +16.882 pp, MADQN +22.740 pp. Beats all four: YES.
- Seed 4: `WSR_w = 0.6455419444172136`. vs rule +0.189 pp, greedy +29.797 pp, Flat +15.690 pp, MADQN +21.549 pp. Beats all four: YES.

Per-seed x scenario official per-episode WSR (percent points), AMS, CDC, and (P14 - rule) in pp:

- Seed 1: C0 100.000 AMS 2.566 CDC 3301.6 (0.000); slack3 39.240 AMS 2.447 CDC 3434.0 (**-8.753**); ratio20 96.257 AMS 3.509 CDC 3518.9 (+0.134); stress 14.557 AMS 5.134 CDC 5751.6 (+1.213)
- Seed 2: C0 100.000 AMS 2.369 CDC 3583.9 (0.000); slack3 49.589 AMS 2.237 CDC 3609.6 (+1.596); ratio20 99.123 AMS 3.287 CDC 3735.1 (+3.000); stress 13.788 AMS 5.105 CDC 5928.9 (+0.444)
- Seed 3: C0 100.000 AMS 2.485 CDC 3597.8 (0.000); slack3 50.009 AMS 2.297 CDC 3647.9 (+2.016); ratio20 97.328 AMS 3.382 CDC 3610.6 (+1.205); stress 15.645 AMS 5.047 CDC 5800.9 (+2.301)
- Seed 4: C0 99.444 AMS 2.530 CDC 3833.3 (-0.556); slack3 45.083 AMS 2.448 CDC 3902.6 (-2.909); ratio20 97.532 AMS 3.326 CDC 3911.9 (+1.409); stress 16.157 AMS 5.066 CDC 6129.7 (+2.813)

CDC is the official per-episode cost-like field used here; no separate per-episode "cost" key was present on these summaries beyond CDC and the usual admitted/success counts.

## Scenario protection

4-seed mean (P14 - EFT rule), need >= -2 pp:

- C0: -0.139 pp
- slack3: **-2.012 pp** (fails the line; the exact value is -2.012216949716959)
- ratio20: +1.437 pp
- stress: +1.693 pp

## Gate: FAIL

Both pre-specified clauses fail:

1. Not every P14 seed strictly exceeds every control (seed 1 is 1.851 pp behind the EFT rule, while still beating Cloud-Greedy, Flat-MAPPO, and Adapted MADQN).
2. slack3 4-seed mean (P14 - rule) is 0.012 pp below the -2 pp protection line.

The negative P14 development result is kept. 21001-21020 remains sealed.

## Action ratios (official and t143u)

Official all-agent-slot group percentages (local / edge / cloud) and t143u first-submission counts were computed from `assignments_*.jsonl` / `actions_*.jsonl` with the t143u denominator rules (unique `(workflow_id, subtask_id)` first submissions; official all-agent-slot kept separate; task counts never inferred from action-vector length). Full tables: `results_8k_20001/action_ratios_t143u.json`.

Background vs idle residual still cannot be split: official logs have no `owner.kind` / background occupancy field (same limitation as t143u). `background_task_count` is therefore null for every arm.

Qualitative pattern (official all-agent-slot mix): P14 is close to the EFT rule (very little local, roughly 42-49% edge and 50-58% cloud). Cloud-Greedy is almost all cloud (~98-99%). Flat-MAPPO and Adapted MADQN use much more local (about 11-38%) and less cloud. These ratios do not replace the gate.

Never-assigned workflow tasks are 0 on C0 and ratio20 for the EFT rule and all four P14 seeds; they appear mainly on slack3/stress and are larger for Flat and MADQN than for P14 or the rule.

## Beta=0.001 diagnostic (not a gate input)

See `BETA_DIAGNOSTIC.md` and `results_8k_20001/BETA_DIAGNOSTIC.json`. Training-generator seed 19911, 200 slots, CPU. Official checkpoints were only copied; any parameter steps ran on throwaway copies. 20001 and 21001 were not used.

Calibration hit the 1e-3 floor because S_PPO at exact zero-init was 1.9237398862781417e-08 (standardized advantages plus `pi_theta = pi_EFT`, so the clipped surrogate is numerically ~0). S_KL = KL(pi_EFT || U_legal) = 0.8390997030064447, so beta_raw = 2.2926237244340516e-08 and the pre-specified clamp produced beta = 0.001. That is a property of the *loss-value* formula at init. It is not, by itself, evidence that KL gradients stay inactive after the actor leaves that point.

Measured mean gradient norms (first minibatch, mean over 10 agents) at frozen official seed-1 snapshots, plus one throwaway step on a copy:

- init: L_PPO ~ -2.0e-9, KL = 0, ||grad L_PPO|| = 0.246, ||grad (beta*KL)|| ~ 5e-20, ratio ~ 0, throwaway Delta theta = 0.0090
- 2000 slots: L_PPO ~ -9.5e-10, KL = 0.0339, ||grad L_PPO|| = 0.212, ||grad (beta*KL)|| = 0.00072, ratio = 0.00378, Delta theta = 0.074
- 4000 slots: L_PPO ~ 3.6e-9, KL = 0.1104, ||grad L_PPO|| = 0.362, ||grad (beta*KL)|| = 0.00140, ratio = 0.00786, Delta theta = 0.085
- 6000 slots: L_PPO ~ 6.9e-9, KL = 0.1205, ||grad L_PPO|| = 0.289, ||grad (beta*KL)|| = 0.00125, ratio = 0.00891, Delta theta = 0.069
- 8000 slots: L_PPO ~ 8.7e-9, KL = 0.1199, ||grad L_PPO|| = 0.193, ||grad (beta*KL)|| = 0.00137, ratio = 0.01047, Delta theta = 0.082

Throwaway PPO updates from a fresh init (same generator seed): after the first epoch KL becomes positive (7.4e-6, then 1.9e-5, then 1.4e-4) and ||grad (beta*KL)|| is small but nonzero. The PPO-policy gradient is already O(0.1-0.5) at init even though L_PPO itself is ~1e-8, which is why a near-zero loss value must not be read as "gradients are off." After leaving init, the KL term at beta=0.001 is active but only about 0.4-1.0% of the PPO-policy gradient norm at mid/late official checkpoints.

This diagnostic does not change the gate, beta, or official checkpoints.

Failed diagnostic attempts were preserved, not deleted: `logs/diagnostics_beta/diagnose_*_fail1_decision_masks.log` (needed to pop `decision_masks` before `evaluate_actions`, as in the calibration script) and `diagnose_*_fail2_vnrom.log` (official `vnrom_*.pt` files are empty OrderedDicts and were skipped). After those fixes the diagnostic wrote JSON successfully; a later Unicode print to a GBK console failed, which did not affect the written files.

## Decision

P14 at the preregistered beta=0.001 **fails** the 20001-20020 development gate. The negative result is kept. 20001-20020 is marked used in the ledger. A P15 beta-calibration scheme that uses a **new** development range is proposed in `P15_BETA_CALIBRATION_PROPOSAL.md` and is **not** run in this round. 21001-21020 remains sealed.
