# P15 independent recompute of the 22001-22020 development gate

- Source: independent_recompute_p15_22001.py (does not import aggregate_p15_22001.py)
- Metric: official per-episode WSR/100, WSR_w = 0.25 * sum of four scenario means
- Prereg 371b917; frozen calibrated beta=0.020537156734731235; gates unchanged after seeing results
- Controls: EFT rule = 0.653588; Cloud-Greedy = 0.347612; Flat max (seed 1) = 0.511224; MADQN max (seed 1) = 0.408542
- Input digest equality: True
- Independent A (official ep WSR) equals B (success/admitted): True
- Every official arm has 20 unique episodes 22001-22020 and no duplicate test seeds: True

## Per P15 seed WSR_w and vs controls (pp)

- seed 1 WSR_w=0.648499  vs rule -0.509 pp, greedy +30.089 pp, Flat +13.727 pp, MADQN +23.996 pp  beats_all=NO
  - C0 WSR=100.0000 pp  AMS=2.325463107017223  CDC=3729.897847989641  vs rule +0.417 pp
  - slack3 WSR=46.9669 pp  AMS=2.2283715274463463  CDC=3622.661896976197  vs rule -0.203 pp
  - ratio20 WSR=97.4389 pp  AMS=3.2143713083323298  CDC=3819.7068358297765  vs rule -1.248 pp
  - stress WSR=14.9937 pp  AMS=5.221022612655478  CDC=6227.592880909112  vs rule -1.002 pp
- seed 2 WSR_w=0.644170  vs rule -0.942 pp, greedy +29.656 pp, Flat +13.295 pp, MADQN +23.563 pp  beats_all=NO
  - C0 WSR=100.0000 pp  AMS=2.4135799644105753  CDC=3533.685535194876  vs rule +0.417 pp
  - slack3 WSR=43.1252 pp  AMS=2.264097960768911  CDC=3660.8560312782693  vs rule -4.044 pp
  - ratio20 WSR=98.7899 pp  AMS=3.2484090210974133  CDC=3654.9627394516583  vs rule +0.103 pp
  - stress WSR=15.7528 pp  AMS=5.2534484207725445  CDC=5888.911633452787  vs rule -0.243 pp
- seed 3 WSR_w=0.655895  vs rule +0.231 pp, greedy +30.828 pp, Flat +14.467 pp, MADQN +24.735 pp  beats_all=YES
  - C0 WSR=99.5833 pp  AMS=2.36561101143186  CDC=3637.697368405429  vs rule +0.000 pp
  - slack3 WSR=48.1118 pp  AMS=2.2339435530257776  CDC=3714.471808956257  vs rule +0.942 pp
  - ratio20 WSR=98.6969 pp  AMS=3.1921613796970836  CDC=3677.403695318014  vs rule +0.010 pp
  - stress WSR=15.9661 pp  AMS=5.198284505465223  CDC=5868.2490757942605  vs rule -0.029 pp
- seed 4 WSR_w=0.651469  vs rule -0.212 pp, greedy +30.386 pp, Flat +14.024 pp, MADQN +24.293 pp  beats_all=NO
  - C0 WSR=100.0000 pp  AMS=2.35342721021168  CDC=3561.771399620481  vs rule +0.417 pp
  - slack3 WSR=45.6835 pp  AMS=2.277826138473426  CDC=3694.8444360982685  vs rule -1.486 pp
  - ratio20 WSR=98.0246 pp  AMS=3.224379472326823  CDC=3589.504951975973  vs rule -0.662 pp
  - stress WSR=16.8796 pp  AMS=5.314755526986007  CDC=5919.083983766717  vs rule +0.884 pp

## Scenario protection (4-seed mean P15-rule, pp; need >= -2)

- C0: +0.313 pp
- slack3: -1.198 pp
- ratio20: -0.449 pp
- stress: -0.097 pp

## Independent gate: FAIL

Negative development result is kept. Blind ranges 21001-21020 and 23001-23020 remain sealed and were not generated or opened.
