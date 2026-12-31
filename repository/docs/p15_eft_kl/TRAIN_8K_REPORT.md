# P15 8k training record

Time: 2026-11-13 14:58:56 to 15:41:13 (Asia/Shanghai).
Driver git: `34f4799`. Frozen beta = 0.020537156734731235 (ef11b9c). Validity pass: 0571dea.
Result: **pass**. Fresh original init; P14 checkpoints were not loaded. Beta was not adjusted from training-time gradient ratios. No 24k, no seed picking.

Output directory: `data/revision_runs_20261024/p15_eft_kl_20261113/runs_p15/seed{1-4}`.
Full driver status (including all checkpoint SHA-256 and correction-head L2): `data/revision_runs_20261024/p15_eft_kl_20261113/logs/train8k/driver_status.json`.

| Seed | Exit | Wall (s) | Complete (s) | Correction heads moved | actor_agent0.pt SHA-256 |
|------|------|----------|--------------|------------------------|-------------------------|
| 1 | 0 | 625.2518000602722 | 620.7080586000811 | yes | `eade1b4d4b916257b16f8b2617c1753b9c80f7ca166c18ae5a282d4c762617fe` |
| 2 | 0 | 635.5811386108398 | 631.4435411999002 | yes | `0a433592e314730435bbc41e3af8aaf31e10406dcfc4cbeffaa938f64df62e2f` |
| 3 | 0 | 640.2169914245605 | 635.9310874000657 | yes | `e1eeddb8c954e474ea17850c2e0935df76d2d838a4fb714c708e0654e4ca02de` |
| 4 | 0 | 635.4754929542542 | 631.3684365998488 | yes | `39225306d1a76aeb133a6dd63629a58f59c177927b56d4ea7e943812ae589ec9` |

Live `models/actor_agent0.pt` and `models/checkpoint_slots_8000/actor_agent0.pt` match the recorded SHA-256 for every seed. Checkpoints were not edited after training.

P14 Flat-MAPPO and Adapted MADQN 24k `complete.json` files remain in place (read-only baselines). 21001-21020, 22001-22020, and 23001-23020 traces did not exist at the time of this record.
