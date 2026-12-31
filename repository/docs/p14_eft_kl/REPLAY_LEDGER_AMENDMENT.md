# REPLAY_LEDGER amendment — 2026-11-13 (Asia/Shanghai)

This amendment is appended after the official 20001-20020 development evaluation. The original 2026-11-12 preregistration rows are not rewritten as if they had already been evaluated; their historical wording is preserved in `REPLAY_LEDGER.md`, and the status change is recorded here and in an explicit update line of that file.

- 19901-19904: unchanged. P14 beta-calibration training-generator seeds only.
- **20001-20020: USED.** P14 official development evaluation on frozen traces for all five methods, git 9a64fbc, beta=0.001. Independent recompute agrees with the frozen aggregator. Development gate **FAIL** (P14 seed 1 does not strictly exceed the EFT-rule control; slack3 4-seed mean (P14 - rule) = -2.012 pp, below -2 pp). Negative result kept. This block must not be reused for a later development decision or for calibrating a new beta.
- **21001-21020: still SEALED.** As of this amendment the range has never been generated, opened, read, or evaluated. It remains forbidden for any development decision and is not a P15 development set.
- Proposed future identities (not generated, not opened, not run): P15 calibration generator 21901-21904; P15 development 22001-22020; P15 sealed blind 23001-23020. See `P15_BETA_CALIBRATION_PROPOSAL.md`.
