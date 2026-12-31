# P14 development gate on 20001-20020

- Metric: official per-episode WSR/100, WSR_w = 0.25 * sum of four scenario means
- Controls: EFT rule = 0.643649; Cloud-Greedy = 0.347568; Flat max (seed 1) = 0.488637; MADQN max (seed 1) = 0.430051
- Input digest equality: True
- Independent recompute A=B: True

## Per P14 seed WSR_w and vs controls (pp)

- seed 1 WSR_w=0.625135  vs rule -1.851 pp, greedy +27.757 pp, Flat +13.650 pp, MADQN +19.508 pp  beats_all=NO
- seed 2 WSR_w=0.656251  vs rule +1.260 pp, greedy +30.868 pp, Flat +16.761 pp, MADQN +22.620 pp  beats_all=YES
- seed 3 WSR_w=0.657454  vs rule +1.381 pp, greedy +30.989 pp, Flat +16.882 pp, MADQN +22.740 pp  beats_all=YES
- seed 4 WSR_w=0.645542  vs rule +0.189 pp, greedy +29.797 pp, Flat +15.690 pp, MADQN +21.549 pp  beats_all=YES

## Scenario protection (4-seed mean P14-rule, pp; need >= -2)

- C0: -0.139 pp
- slack3: -2.012 pp
- ratio20: +1.437 pp
- stress: +1.693 pp

## Gate: FAIL

Negative development result is kept. Blind range 21001-21020 was not generated or opened.
