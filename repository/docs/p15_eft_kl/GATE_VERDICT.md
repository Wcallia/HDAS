# P15 development gate on 22001-22020

- Metric: official per-episode WSR/100, WSR_w = 0.25 * sum of four scenario means
- Controls: EFT rule = 0.653588; Cloud-Greedy = 0.347612; Flat max (seed 1) = 0.511224; MADQN max (seed 1) = 0.408542
- Input digest equality: True
- Independent recompute A=B: True

## Per P15 seed WSR_w and vs controls (pp)

- seed 1 WSR_w=0.648499  vs rule -0.509 pp, greedy +30.089 pp, Flat +13.727 pp, MADQN +23.996 pp  beats_all=NO
- seed 2 WSR_w=0.644170  vs rule -0.942 pp, greedy +29.656 pp, Flat +13.295 pp, MADQN +23.563 pp  beats_all=NO
- seed 3 WSR_w=0.655895  vs rule +0.231 pp, greedy +30.828 pp, Flat +14.467 pp, MADQN +24.735 pp  beats_all=YES
- seed 4 WSR_w=0.651469  vs rule -0.212 pp, greedy +30.386 pp, Flat +14.024 pp, MADQN +24.293 pp  beats_all=NO

## Scenario protection (4-seed mean P15-rule, pp; need >= -2)

- C0: +0.313 pp
- slack3: -1.198 pp
- ratio20: -0.449 pp
- stress: -0.097 pp

## Gate: FAIL

Negative development result is kept. Blind ranges 21001-21020 and 23001-23020 remain sealed and were not generated or opened.
