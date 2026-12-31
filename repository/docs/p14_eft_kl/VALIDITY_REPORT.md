# P14 validity report

Time: 2026-11-12 17:42:13 (Asia/Shanghai)
Code at the successful run: 8df4865 (after logit-deepcopy fix). Frozen beta = 0.001 from 5787e4e.
Result: **pass**.

## Checks

1. Legal-action mask: teacher and policy illegal mass max = 0 on the rollout. Pass.
2. Infer vs evaluate_actions log-prob alignment: max abs diff = 0.0 (threshold 1e-5). Missing EFT raises. Pass.
3. KL gradients on a separate copy: at exact zero-init, D_KL(pi_EFT || pi_theta) = 0 (expected). After a 0.05 last-layer perturbation, KL > 0 and last-layer grads are nonzero. Adding beta*KL to a log-prob backward changes those grads relative to the log-prob-only backward. After one real PPO update, KL is again > 0 and has grads. Pass.
4. Numerical stability: KL finite with masks; first PPO update last-layer weights moved; logged eft_kl finite. Pass.
5. Short training: seed 1, 1200 env slots, CPU, exit 0, 6 logged episodes, all policy_loss and eft_kl finite, eft_kl became positive. Wall ~163 s. Pass.

## Traces

The frozen 19001-19020 traces exist at
data/revision_runs_20261024/frozen_traces/settingC_19001-19020
and were **not** written or used as a performance set. The script's path search missed that folder, so mask / log-prob / KL checks used a fresh 200-slot training-generator rollout (same env flags as P14, CPU). That is sufficient for the implementation checks; it is not a 19001 WSR evaluation. 20001-20020 and 21001-21020 were not created or opened.
