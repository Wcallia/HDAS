# t181u accessible-range seed audit

Timezone: Asia/Shanghai (UTC+8). This audit precedes registration of the development range. The range is not pre-guessed into existence by generating traces first.

## Method
1. Reuse the t164 SCAN_REPORT / SEED_INVENTORY occupied-identity ledger (training seeds, eval ranges, reserved windows, diagnostic generators).
2. Add identities revealed after that scan: official t164/t178 evaluation 26001-26200 (now used; hypothesis source only), and generator_seed 26931 (training_signal_audit, dir gen26931_seed1_8k).
3. Narrow post-t164 audit of directory names under the repo, data/revision_runs_20261024, and D:\hdas_t164u, plus docs/tools ledger text. EXTRA_N = 0 identity IDs outside the known occupied set. 27001 appears in SCAN_REPORT only as a previously clean unused-candidate mention, not as a used eval or generator identity.
4. A broad walk of D:\hdas_t164u evaluation jsonl for identity numbers was started and stopped because it hung with no output; it is not treated as a completed additional source. The registration decision uses the completed ledger and directory/name audit, not that incomplete walk.
5. Stream-offset collision check: official offsets are 0, 400000, 500000, 600000, 700000, 800000, 900000. A pair (T, S) collides iff T-S equals a difference of those offsets, not merely if |T-S| < 100000.

Sealed ranges 21001-21020 and 23001-23020 were not generated or opened for this audit.

## Occupied ranges (do not register as new)
1-4 training; 10001-10060; 11001-11020; 12001-12020; 13001-13020; 14001-14020; 15001-15060 reserved; 16001-16020 reserved; 17001-19020 (including 18901-18904); 19901-19904; 20001-20040 (20021-20040 is an existing holdout, not new); 21001-21020 sealed; 21901-21904 and 21911; 22001-22020; 23001-23020 sealed; 24001-24020 P16 dev already on disk; 25001-25020 t163u FAIL; 25931-25938 t157u diagnostic training generators; 26001-26200 t164/t178 official (hypothesis source only); 26931 training_signal_audit generator_seed.

Used ranges that must not pose as new development input: 24001-24020, 25001-25020, 26001-26200.

## Registered development range
27001-27040 inclusive, N=40. First conventional thousand-start window after 26200 and after used generator 26931 that this audit found unused. No settingC traces for 27001-27200 existed at audit time.

Stream checks (selected): 27001-26931=70, 27040-26931=109, 27001-26200=801, 27001-25938=1063, 27001-25020=1981, 27001-24020=2981, 27001-22020=4981, 27001-20040=6961, 27001-4=26997. None equals a difference of official stream offsets. Therefore no stream collision with those occupied identities.

Scenes for generation (after freeze only): slack3 and stress. C0 and ratio20 are not generated for this experiment.

## N and budget rationale
N=40 gives df=39 for the pre-registered paired t interval on input blocks, which is enough for a development hypothesis test without approaching official n=200 cost. Expected wall with 4 workers is about 1.5-2.5 hours (see BUDGET.md). Full N will be run; no result-driven stopping.
