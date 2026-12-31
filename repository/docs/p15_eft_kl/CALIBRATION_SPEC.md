# P15 β calibration specification

Frozen in the same commit as `PREREG.md`, before any P15 β measurement. If this file and the PREREG disagree, the run must stop rather than improvise. This is the implementer's checklist for section 3 of the PREREG.

## Inputs (read-only)

Official P14 8k checkpoints, copied into a P15 working directory, never written back:

- `data/revision_runs_20261024/p14_eft_kl_20261112/runs_p14/seed{i}/models/checkpoint_slots_8000/` for i=1,2,3,4
- Fingerprints: `BASELINE_FREEZE.md`

Training-generator seeds, not eval traces: 21901, 21902, 21903, 21904.
Pairing is fixed: P14 seed i is rolled out with generator seed 21900+i.

## Environment and rollout

- Device: CPU
- 200 environment slots per checkpoint (equals `--episode_length 200`)
- Flags identical to P14/P15 training, including
  `--preset settingC --c0_r1_protocol --c0_r1_arrival_horizon 200 --gamma 1.0 --cloud_max_concurrency 2 --train_scenario_mix --eft_fixed_prior --eft_fixed_prior_scale 6.978305848598663 --episode_length 200 --num_mini_batch 1 --ppo_epoch 15 --data_chunk_length 10`
- `--eft_kl_beta` may be set to 0 during this measurement because the KL gradient is taken unscaled. The measured quantities do not depend on a trial β.
- Load actor and critic weights from the copied official 8k snapshot. Official `vnrom_*.pt` files are empty OrderedDicts: do not load them; use the freshly constructed value normalizer in the runner, together with the loaded critic and the on-policy value predictions from this rollout.
- One on-policy `rollout` then `compute`, then a single PPO minibatch pass with **no optimizer step** and no write to official checkpoints.
- Never read or write 20001-20020, 21001-21020, 22001-22020, or 23001-23020. Never use WSR.

## Per-minibatch quantities

For each minibatch produced by the same generator as `R_MAPPO.train` (expected: 10 agents × 1 minibatch per checkpoint, up to 40 candidate batches):

1. Form `L_PPO_policy` = clipped PPO surrogate `policy_action_loss` (importance-ratio clip, actor/decision masks as in `r_mappo.py`). Do **not** add the entropy term. Do **not** include the critic/value loss.
2. Form `KL` = `mean_kl_from_logits(teacher, policy_logits, actor_masks)` with the P14 teacher `softmax(-λ · EFT)` over legal actions, including background-job EFT capture.
3. `g_PPO` = L2 norm of gradients of `L_PPO_policy` with respect to **actor parameters only** (`policy.actor.parameters()`).
4. `g_KL` = L2 norm of gradients of unscaled `KL` with respect to **the same actor parameters only**.
5. Critic parameters must not contribute to either norm. Zero the actor grads between the two backwards.

## Validity filter (frozen before measuring)

A minibatch is valid if and only if all of the following hold:

- actor decision / legal mask sum > 0
- `L_PPO_policy`, `KL`, `g_KL`, and `g_PPO` are all finite
- `g_PPO` > 1e-12

Do not add further exclusion rules after seeing values.

## Summary and β

Let S be the list of ratios `g_KL / g_PPO` on valid minibatches, pooled across all four checkpoints.

- `r` = median(S). If |S| is even, r is the arithmetic mean of the two central values after sorting.
- `beta` = 0.1 / r
- This single beta is shared by P15 seeds 1-4.

## Stop conditions (no fallback, no clamp, no algorithm change)

Stop immediately, report the exit code and the last 30 log lines, and do not start validity, 8k, or 22001 generation if any of the following holds:

- any checkpoint has fewer than 5 valid minibatches
- the total number of valid minibatches is fewer than 20
- r is non-finite or r <= 0
- beta is non-finite or beta is outside the closed interval [1e-4, 1e2]

## Record

Write, then commit before validity or training: per-batch rows (checkpoint, agent, minibatch index, mask sum, L_PPO_policy, KL, g_KL, g_PPO, ratio, valid flag), rollout digests, official checkpoint fingerprints, r, beta, stop-or-pass, and the git HEAD of the calibration script.
