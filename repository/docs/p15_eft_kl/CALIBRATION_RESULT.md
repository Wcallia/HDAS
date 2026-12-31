# P15 beta calibration result

- Time: 2026-11-13 14:45:45 to 2026-11-13 14:46:14 (Asia/Shanghai)
- Code: `6d208810761ea7d235a17b70d4af3431b2f8baab`
- Spec: CALIBRATION_SPEC.md / PREREG 371b917
- Inputs: official P14 8k checkpoints seeds 1-4, copied only; generators 21901-21904; 200 slots; CPU
- Valid minibatches: 40 (per checkpoint: seed1=10, seed2=10, seed3=10, seed4=10)
- r = median(g_KL / g_PPO) = 4.869223198
- beta = 0.1 / r = 0.02053715673
- Allowed range: [0.0001, 100]; no clamp was applied
- This beta is shared by P15 seeds 1-4 and will not be changed from WSR or later gradient ratios

Per-batch rows and digests: calibration_result.json
