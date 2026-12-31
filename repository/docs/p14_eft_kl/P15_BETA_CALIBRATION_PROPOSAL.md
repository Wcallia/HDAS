# P15 proposal: non-degenerate beta calibration (not run)

Status: proposal only. P14 at frozen beta=0.001 is a kept negative development result on 20001-20020. This is not an erratum of the P14 prereg or of the clamped value 0.001. Nothing in this file is to be executed until a new prereg is frozen and RICK authorizes a new round.

## Why a new scheme is needed

P14 prereg f9c9404 section 3 set beta = S_PPO / S_KL at a freshly initialized actor, with S_PPO = mean |clipped PPO surrogate| and S_KL = mean KL(pi_EFT || U_legal), then clamped to [1e-3, 1e3]. At exact zero-init, pi_theta equals the EFT teacher, so KL(pi_EFT || pi_theta) = 0 and importance weights are 1. After advantage standardization the minibatch-mean advantage is near 0, and S_PPO is therefore ~1e-8. S_KL (teacher vs legal uniform) stays O(1). The ratio falls to ~2e-8 and hits the floor. That clamp was a pre-specified outcome and was followed.

The training-data diagnostic (not a gate input) shows that this is a failure of the *init-time loss-value scale*, not proof that the KL regularizer is inert. At official mid/late checkpoints, KL(pi_EFT || pi_theta) is O(0.03-0.12) and ||grad (beta*KL)|| is nonzero, but at beta=0.001 it is only about 0.4-1.0% of ||grad L_PPO||. A P15 calibration should measure the regularizer after the policy has left the zero-init point, and should match gradient scales rather than the degenerate init surrogate.

## Proposed P15 protocol (to be frozen in a future prereg before any new result)

1. Keep P14 negative. Do not unseal or reuse 21001-21020. Do not reuse 20001-20020 for a new development decision.

2. Register new unused ranges (identities only, chosen by the same ledger rule of taking the next free 20-block above already reserved ranges):
   - Training-generator calibration seeds: 21901-21904 (not an eval replay block; not 19901-19904, which remain P14 calibration seeds).
   - Development eval: **22001-22020**.
   - Sealed blind test: **23001-23020**, never generated or opened in the P15 development stage.
   - 21001-21020 stays sealed and is not a P15 development set.

3. Single-factor method still starts from the P13 configuration (same network, lambda=6.978305848598663, env, reward, scenario mix, seeds 1-4, 8000 slots including drain, original initialization, fresh training). The only intended training-time change remains L = L_PPO + beta * KL(pi_EFT || pi_theta) with the same teacher definition as P14, including background-job EFT capture.

4. Recalibrate beta only on training-generator data (21901-21904), never on development or blind WSR, and never by seed-swapping or checkpoint shopping.

5. Change the scale estimator, with every constant frozen in the P15 prereg before it is run, for example:
   - Build a throwaway P14 actor (do not write official checkpoints).
   - Warm it up for a pre-specified U PPO update epochs or a pre-specified slot budget (recommendation to freeze: U = 1 epoch after a 200-slot rollout, or a 400-slot short run — one number, not a search).
   - At that off-init point, on the same training-generator minibatches, record mean ||grad L_PPO|| and mean ||grad KL|| (L_PPO = clipped surrogate; grads over actor parameters).
   - Set beta so that ||grad (beta * KL)|| / ||grad L_PPO|| equals a pre-specified target ratio rho (recommendation to freeze: rho = 0.1), then clamp to a pre-specified interval (recommendation: still [1e-3, 1e3], plus a hard fail if KL or either grad norm is non-finite or if mean ||grad KL|| <= 1e-12).
   - Do not fall back to WSR if the clamp triggers; record the clamped value and proceed, or pre-specify a single alternative (e.g. fail the calibration and stop) in the prereg. Do not retune rho from WSR.

6. Validity checks as in P14, including KL-gradient checks off the zero-init point. If they fail, stop.

7. If validity passes, train four seeds for 8000 slots at the frozen beta, then evaluate all five methods on new frozen 22001-22020 traces (four scenario-specific blocks, same-input, digest-verified). Gates stay the same structure as f9c9404: each P14/P15 seed must strictly exceed each of the four controls (rule and Cloud-Greedy deterministic singles; Flat and MADQN max over seeds 1-3 of the same-recipe retrain or a newly registered same-recipe retrain), and every scenario's 4-seed mean (method - EFT rule) >= -2 pp. Independent recompute required.

8. If the P15 development gate fails, keep the negative and do not open 23001-23020. If it passes, freeze candidates and the analysis plan, then stop for an independent unsealing decision. Never open 21001-21020 as a substitute.

This proposal is not executed in t149u.
