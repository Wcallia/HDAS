# P15 validity report

- Result: **pass**
- Time wall: 167.6 s (Asia/Shanghai clock in logs)
- Frozen beta: 0.02053715673473124 (calibration commit ef11b9c)
- Generator for mask/log-prob/KL checks: training seed 21911, 200 slots, CPU (no eval traces opened)

## Checks (items 1-5 are gates)

1. Legal-action mask: illegal_ok=True. Pass.
2. Infer vs evaluate_actions log-prob: max abs diff = 0.0 (threshold 1e-5). missing EFT raises=True. Pass.
3. Actor-only finite grads for KL and L_PPO_policy (critic grads must be zero on these backwards); short update on the work copy moves last-layer weights. actor_only_pass=True first_update_moved=True.
4. Numerical stability: kl_finite=True first_update_eft_kl_finite=True.
5. Short training seed 1, 1200 env slots, CPU: exit=0 finite=True eft_kl_any_positive=True wall=156.9s.

## Observation (not a gate): real-task vs background constraint mass

- Classifier: dag_node_mask_sum>0 => real_task, else background
- Real-task active rows: n=896 mean KL=0.0
- Background active rows: n=1104 mean KL=0.0

20001-20020, 21001-21020, 22001-22020, and 23001-23020 were not created or opened.
The KL values of 0.0 on both kinds were measured on the fresh-init policy used for the mask/log-prob checks, where pi_theta = pi_EFT so D_KL is identically 0 on every row; this is expected and is not a missing-constraint failure. After the first PPO update on the work copy, overall KL = 1.110903670863594e-05 with nonzero actor gradients. The 1200-slot short run logged 60 finite positive-capable eft_kl values (all finite; many strictly positive, e.g. first eight 0.0022841109438842314, 0.0008587095538854212, 0.001962804614439671, 0.0005806920163531092, 0.0032644364576086995, 0.0009563526374342452, 0.006621977039365825, 0.002317790469045322).
