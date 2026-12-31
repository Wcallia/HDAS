# P14 implementation notes (KL term + background-job EFT)

This commit adds the single-factor P14 training change frozen in `PREREG.md` (`f9c9404`). No development evaluation is performed here. Beta is not yet a number; it is calibrated next on seeds 19901-19904 and committed before any 20001 result.

## Loss

During PPO actor updates only:

    L_P14 = L_PPO + beta * D_KL(pi_EFT || pi_theta)

- `pi_EFT` is `softmax` of the same legal-action scores as the frozen EFT prior: `-lambda * EFT` with `lambda = 6.978305848598663`, illegal actions filled with `-1e10`, and the cached rule fallback on rows with no finite legal EFT.
- `pi_theta` is the current masked actor distribution (prior + correction), from the same logits that `evaluate_actions` uses for the PPO surrogate. Inference is unchanged: no teacher, no hard EFT mask, no action rewrite.
- The KL is averaged over the same actor/decision masks as the PPO surrogate, in float64, then added (cast to the surrogate dtype) before `backward`. Flag `--eft_kl_beta` (default 0) disables the term and leaves the P13 path.

## Background-job EFT

If an agent has no bound DAG subtask at the decision instant, decision-time EFT (teacher, prior features, residual features, cached fallback) is computed with the same `_projected_completion_time` formula after temporarily setting `agent.state.task_e_s = 3e9`. The override is restored immediately and does not change bind / step / execute. The EFT-rule baseline is not modified.

## Scripts added under `docs/p14_eft_kl/`

- `calibrate_beta.py` — PREREG section 3, training-generator seeds 19901-19904, CPU.
- `run_validity.py` — mask, log-prob alignment, KL gradients on a model copy, numerical checks, short 1200-slot run.
- `run_p14_8k.py` — seeds 1-4, 8000 slots, CUDA, waits if a Flat-MAPPO retrain job owns the GPU.
- `watch_baseline_retrain.py` — queues remaining Flat / MADQN seeds without killing or duplicating running jobs.
