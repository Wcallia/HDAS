# P14 beta calibration result

- Time: 2026-11-12 17:36:03 (Asia/Shanghai)
- Code: `00e0ff89ddd6ecf98445811602a13712a9069d68`
- Seeds: [19901, 19902, 19903, 19904], 200 env slots each, training generator, CPU
- S_PPO (mean |surrogate policy loss| at init) = 1.923739886e-08
- S_KL (mean D_KL(pi_EFT || U_legal)) = 0.839099703
- beta_raw = S_PPO / S_KL = 2.292623724e-08
- beta (frozen, clamped) = 0.001
- Per-seed S_PPO: [2.5749206411518345e-08, 1.2457370646146159e-08, 1.9550323138162184e-08, 1.9192695255298987e-08]
- Per-seed S_KL: [0.8355134463832419, 0.8570970038430374, 0.8748164173001172, 0.7889719444993819]
- Transition digests: see calibration_result.json

## Notes

Calibration followed PREREG f9c9404 section 3 exactly and is not a WSR search.

S_PPO is the mean absolute PPO surrogate at initialization. After advantage
standardization the minibatch mean advantage is near 0, and because the
zero-init actor equals the EFT teacher (measured D_KL(pi_EFT || pi_theta) = 0
on every seed), importance weights are 1, so the surrogate is numerically
around 1e-8 rather than a useful scale. S_KL = mean D_KL(pi_EFT || U_legal)
is finite and far above 1e-12 (~0.84). Therefore beta_raw = S_PPO/S_KL
(~2.29e-8) is below the pre-specified interval [1e-3, 1e3] and is clamped
to 1e-3, which is marked here. This is not a calibration failure under the
prereg (failure is only non-finite S_PPO/S_KL or S_KL <= 1e-12).

Frozen beta = 0.001. It will not be changed from development or blind WSR.
