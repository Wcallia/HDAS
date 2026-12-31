# P15 development-gate report (22001-22020) — negative result

Time zone: Asia/Shanghai.
This is a development-stage record. It does not claim superiority. Beta was not changed after calibration. No seed was picked. The budget was not extended to 24k. Paper TeX was not edited. P14 records and the P14 negative result (commit `a520680`) were not modified.

## Verdict

**FAIL** (official aggregator exit 5 at 2026-11-13 18:26:24; independent recompute, which does not import the aggregator, agrees exactly).

Pre-registered gates (PREREG `371b917`, same structure as P14):

1. Each of the four P15 seeds must strictly exceed all four baseline controls on four-scenario equal-weighted per-episode WSR, WSR_w = 0.25 * sum of the four scenario means of per-episode WSR.
2. For every scenario, the four-seed mean of (P15 − EFT rule) must be >= -2 percentage points.

Outcome:

- Gate 1 **fails**: seeds 1, 2 and 4 do not strictly exceed the EFT-rule control. Seed 3 does beat all four controls.
- Gate 2 **passes**: scenario-protection minima are all above -2 pp (lowest: slack3 -1.198 pp).
- Combined gate: **FAIL**.

The negative result is kept. **21001-21020** and **23001-23020** remain sealed and were never generated, opened, read, or evaluated. 22001-22020 is now a used development block and must not be reused to choose beta, pick seeds, or change gates.

## Frozen configuration

- Branch: `feat/p15-eft-kl-beta-20261113`
- Calibrated beta (shared by seeds 1-4): `0.020537156734731235` = 0.1/r with r = median(g_KL/g_PPO) = 4.869223198306019 on 40/40 valid actor-only minibatches from official P14 8k checkpoints and generators 21901-21904 (commit `ef11b9c`). No clamp. Not chosen from P14 or P15 WSR.
- Training: four seeds, 8000 env slots including drain, fresh original init, CUDA, driver git `34f4799`, finished 2026-11-13 15:41:13, `pass=True`. See `TRAIN_8K_REPORT.md`. Beta was not adjusted from any training observable.
- Eval/aggregation scripts frozen in `8028ffc` **before** 22001 traces or eval.
- Eval driver git `8028ffc`, started 2026-11-13 16:47:45, finished 2026-11-13 18:26:23, 48/48 official jobs `ok=True` (12 arms x 4 scenarios; the preregistered design, not a 36-job subset).
- Baselines: frozen P14 Flat-MAPPO and Adapted MADQN 24k checkpoints (no retrain); EFT rule (`--baseline heft`) and Cloud-Greedy (`--baseline cloud_greedy`).

## Controls on 22001-22020

| Control | Statistic | WSR_w |
|---------|-----------|-------|
| EFT placement rule | deterministic single | 0.6535884927182081 |
| Cloud-Greedy | deterministic single | 0.34761155111938363 |
| Flat-MAPPO | max of seeds 1-3 (seed 1) | 0.5112243057335768 |
| Adapted MADQN | max of seeds 1-3 (seed 1) | 0.4085416209962246 |

Flat per-seed WSR_w: seed 1 = 0.5112243057335768, seed 2 = 0.3754018965369669, seed 3 = 0.4592718339726012.
MADQN per-seed WSR_w: seed 1 = 0.4085416209962246, seed 2 = 0.33137555958415926, seed 3 = 0.36174396792051844.

## P15 WSR_w versus controls

Values are official per-episode WSR/100, independently recomputed; A (episode WSR) equals B (success/admitted) on every episode of every arm.

| Seed | WSR_w | vs rule (pp) | vs Greedy (pp) | vs Flat (pp) | vs MADQN (pp) | Beats all? |
|------|-------|--------------|----------------|--------------|---------------|------------|
| 1 | 0.6484987157746109 | -0.509 | +30.089 | +13.727 | +23.996 | NO |
| 2 | 0.6441696208026132 | -0.942 | +29.656 | +13.295 | +23.563 | NO |
| 3 | 0.6558953301008926 | +0.231 | +30.828 | +14.467 | +24.735 | YES |
| 4 | 0.6514692524073917 | -0.212 | +30.386 | +14.024 | +24.293 | NO |

Exact vs-rule differences (pp): seed 1 = -0.5089776943597135, seed 2 = -0.9418871915594873, seed 3 = +0.23068373826845567, seed 4 = -0.21192403108163393.

## Scenario protection (4-seed mean P15 − rule, need >= -2 pp)

| Scenario | 4-seed mean (P15 − rule) |
|----------|--------------------------|
| C0 | +0.3125000000000072 pp |
| slack3 | -1.1977466977467057 pp |
| ratio20 | -0.4494131271305102 pp |
| stress | -0.09744535385519809 pp |

## Per seed × scenario: official per-episode WSR, AMS, CDC

WSR here is the official equal-weighted mean of per-episode WSR fractions (the gate quantity). The official summary's top-level WSR percent can differ from 100 times this mean (it is not the gate statistic) and is listed for completeness.

### P15

| Seed | Scenario | mean ep WSR | official summary WSR % | AMS mean | CDC mean | admitted | successful | failed | unfinished |
|------|----------|-------------|------------------------|----------|----------|----------|------------|--------|------------|
| 1 | C0 | 1.000000 | 100.0 | 2.325463107017223 | 3729.897847989641 | 204 | 204 | 0 | 0 |
| 1 | slack3 | 0.46966866466866464 | 46.07843137254902 | 2.2283715274463463 | 3622.661896976197 | 204 | 94 | 5 | 13 |
| 1 | ratio20 | 0.9743893385197733 | 97.06601466992664 | 3.2143713083323298 | 3819.7068358297765 | 409 | 397 | 0 | 0 |
| 1 | stress | 0.1499368599100057 | 14.180929095354523 | 5.221022612655478 | 6227.592880909112 | 409 | 58 | 0 | 153 |
| 2 | C0 | 1.000000 | 100.0 | 2.4135799644105753 | 3533.685535194876 | 204 | 204 | 0 | 0 |
| 2 | slack3 | 0.43125152625152624 | 41.666666666666664 | 2.264097960768911 | 3660.8560312782693 | 204 | 85 | 3 | 9 |
| 2 | ratio20 | 0.98789898989899 | 98.53300733496333 | 3.2484090210974133 | 3654.9627394516583 | 409 | 403 | 0 | 1 |
| 2 | stress | 0.15752796705993638 | 14.91442542787286 | 5.2534484207725445 | 5888.911633452787 | 409 | 61 | 0 | 154 |
| 3 | C0 | 0.9958333333333332 | 99.50980392156863 | 2.36561101143186 | 3637.697368405429 | 204 | 203 | 0 | 0 |
| 3 | slack3 | 0.48111832611832606 | 45.09803921568628 | 2.2339435530257776 | 3714.471808956257 | 204 | 92 | 9 | 9 |
| 3 | ratio20 | 0.9869687035991384 | 98.53300733496333 | 3.1921613796970836 | 3677.403695318014 | 409 | 403 | 0 | 0 |
| 3 | stress | 0.15966095735277325 | 15.158924205378973 | 5.198284505465223 | 5868.2490757942605 | 409 | 62 | 0 | 154 |
| 4 | C0 | 1.000000 | 100.0 | 2.35342721021168 | 3561.771399620481 | 204 | 204 | 0 | 0 |
| 4 | slack3 | 0.45683483183483187 | 44.6078431372549 | 2.277826138473426 | 3694.8444360982685 | 204 | 91 | 3 | 9 |
| 4 | ratio20 | 0.9802460003764351 | 97.79951100244499 | 3.224379472326823 | 3589.504951975973 | 409 | 400 | 0 | 2 |
| 4 | stress | 0.1687961774183002 | 16.13691931540342 | 5.314755526986007 | 5919.083983766717 | 409 | 66 | 0 | 157 |

### EFT rule and Cloud-Greedy

| Method | Scenario | mean ep WSR | official summary WSR % | AMS mean | CDC mean |
|--------|----------|-------------|------------------------|----------|----------|
| EFT rule | C0 | 0.9958333333333332 | 99.50980392156863 | 2.4932825031260357 | 3587.021011437921 |
| EFT rule | slack3 | 0.47169580419580426 | 48.03921568627451 | 2.3070657946944353 | 3602.8354760068905 |
| EFT rule | ratio20 | 0.9868698893698893 | 98.53300733496333 | 3.191258894772933 | 3659.0963049061975 |
| EFT rule | stress | 0.15995494397380586 | 14.91442542787286 | 5.323546895333776 | 5834.712286436009 |
| Cloud-Greedy | C0 | 0.9027522477522478 | 88.23529411764706 | 4.753633136654474 | 6796.1591377853965 |
| Cloud-Greedy | slack3 | 0.0 | 0.0 | 4.316519858174063 | 6674.834579702276 |
| Cloud-Greedy | ratio20 | 0.4876939567252867 | 46.45476772616137 | 6.787206861913347 | 6557.468315279124 |
| Cloud-Greedy | stress | 0.0 | 0.0 | 7.996736553972866 | 10138.391788399622 |

### Flat-MAPPO and Adapted MADQN (per-episode means)

| Method | Seed | C0 WSR / AMS / CDC | slack3 WSR / AMS / CDC | ratio20 WSR / AMS / CDC | stress WSR / AMS / CDC |
|--------|------|--------------------|------------------------|-------------------------|------------------------|
| Flat | 1 | 0.9197999222999222 / 4.393165628040437 / 3099.905121910307 | 0.08552308802308803 / 2.436917032486599 / 3810.7449344991037 | 0.9425675465838509 / 4.482324046814987 / 2735.1286011712627 | 0.09700666602744608 / 4.987834595106044 / 5073.196207053819 |
| Flat | 2 | 0.7409817959817959 / 5.746406531796048 / 2360.342816188608 | 0.005 / 2.303784151117514 / 2972.0183258754146 | 0.7351783291303752 / 5.843726488804246 / 2078.346176230647 | 0.020447461035696328 / 5.583919807515306 / 4238.8497125204 |
| Flat | 3 | 0.881182706182706 / 5.113544573008797 / 2174.181042709478 | 0.006666666666666666 / 3.5730783920500726 / 1658.2808933511071 | 0.9211791868735603 / 4.970556131481237 / 1884.66921461575 | 0.02805877616747182 / 5.112251692055812 / 4438.813044025166 |
| MADQN | 1 | 0.8193750693750694 / 5.354665164434929 / 2744.0796749292094 | 0.0035714285714285718 / 2.4227230149908823 / 3740.8111962855464 | 0.787825834899684 / 5.5686773457286245 / 2630.9924954194294 | 0.023394151138716353 / 5.456504628055671 / 4744.8798170975915 |
| MADQN | 2 | 0.614669497169497 / 5.896676038242002 / 2624.7232291121477 | 0.0 / 2.508784821111931 / 3660.521657297293 | 0.6862328345378217 / 5.8331048313039116 / 2657.633926856786 | 0.024599906629318397 / 5.0348878843073575 / 5335.52410465371 |
| MADQN | 3 | 0.6843661893661894 / 6.070109371944936 / 2308.740854395946 | 0.013636363636363636 / 2.533700149428154 / 3108.1915551191933 | 0.7439733186795207 / 5.746270840660286 / 2201.9215766194175 | 0.005 / 5.998320627004972 / 3905.7887508444533 |

## Input consistency and job completeness

- Input digest equality: **True** for all four scenarios (12 arms, 20 episodes each). Workflow digests: 20/20 same, 0 diff. Exogenous trail SHA-256: 20/20 same, 0 missing, 0 diff. Official aggregator and independent recompute produced identical `input_digest_equality.json`.
- Independent A=B: **True**, 0 mismatches. Repeated WSR_w matches the official gate values exactly (difference 0 or < 1e-15).
- Inventory: 48/48 official arms have `summary.json`; every arm has 20 unique test seeds 22001-22020, 0 duplicates, 20 action files, `complete_20=True`.
- Job exits: 48/48 `ok=True` in `logs/eval8k/driver_status.json`. Driver `pass=True` (jobs completed). Aggregator exit 5 records the pre-registered gate failure, not a job crash.

## Action ratios

Official all-agent-slot percentages and t143u first-submission percentages come from the frozen independent script (`count_action_denominators.py` over `actions_*.jsonl` / `assignments_*.jsonl`). Residual agent slots cannot be split into background vs idle: official logs have no `owner.kind` (same limitation as t143u). These ratios are observational and do not replace the gate.

Percentages are of the stated denominator (all agent-slots, or first submissions of unique (workflow_id, subtask_id)).

| Arm | Scenario | Official local / edge / cloud % | First-sub local / edge / cloud % | First n | Never-assigned wf tasks |
|-----|----------|----------------------------------|----------------------------------|---------|-------------------------|
| heft | C0 | 0.008661 / 40.985855 / 59.005485 | 0.000000 / 58.884804 / 41.115196 | 1632 | 0 |
| heft | slack3 | 0.019334 / 43.213749 / 56.766917 | 0.000000 / 58.189655 / 41.810345 | 1624 | 8 |
| heft | ratio20 | 0.007011 / 41.618059 / 58.374930 | 0.000000 / 57.029340 / 42.970660 | 3272 | 0 |
| heft | stress | 0.042241 / 40.705234 / 59.252525 | 0.000000 / 56.911009 / 43.088991 | 3704 | 1204 |
| cloud_greedy | C0 | 0.000000 / 1.530023 / 98.469977 | 0.000000 / 4.166667 / 95.833333 | 1632 | 0 |
| cloud_greedy | slack3 | 0.000000 / 1.531686 / 98.468314 | 0.000000 / 3.882784 / 96.117216 | 1372 | 260 |
| cloud_greedy | ratio20 | 0.000000 / 2.062535 / 97.937465 | 0.000000 / 6.323099 / 93.676901 | 2743 | 529 |
| cloud_greedy | stress | 0.000000 / 1.669421 / 98.330579 | 0.000000 / 4.458599 / 95.541401 | 2054 | 2854 |
| p15_s1 | C0 | 0.217956 / 42.963337 / 56.818707 | 0.306373 / 56.311275 / 43.382353 | 1632 | 0 |
| p15_s1 | slack3 | 0.193340 / 46.743287 / 53.063373 | 0.429711 / 56.906077 / 42.664211 | 1629 | 3 |
| p15_s1 | ratio20 | 0.319686 / 41.386708 / 58.293606 | 0.702934 / 54.064792 / 45.232274 | 3272 | 0 |
| p15_s1 | stress | 0.411387 / 44.205693 / 55.382920 | 0.618113 / 53.748992 / 45.632894 | 3735 | 1173 |
| p15_s2 | C0 | 0.265589 / 41.978926 / 57.755485 | 0.735294 / 58.639706 / 40.625000 | 1632 | 0 |
| p15_s2 | slack3 | 0.390977 / 45.069817 / 54.539205 | 0.552826 / 57.063882 / 42.383292 | 1628 | 4 |
| p15_s2 | ratio20 | 0.410824 / 41.768087 / 57.821088 | 0.427873 / 56.448655 / 43.123472 | 3272 | 0 |
| p15_s2 | stress | 0.855831 / 42.380165 / 56.764004 | 0.294118 / 55.909091 / 43.796791 | 3753 | 1155 |
| p15_s3 | C0 | 0.046189 / 42.794457 / 57.159353 | 0.061275 / 58.272059 / 41.666667 | 1632 | 0 |
| p15_s3 | slack3 | 0.073040 / 47.136412 / 52.790548 | 0.124224 / 58.322981 / 41.552795 | 1610 | 22 |
| p15_s3 | ratio20 | 0.070107 / 40.353337 / 59.576556 | 0.122249 / 56.112469 / 43.765281 | 3272 | 0 |
| p15_s3 | stress | 0.049587 / 44.532599 / 55.417815 | 0.053305 / 56.023454 / 43.923241 | 3765 | 1143 |
| p15_s4 | C0 | 0.064954 / 40.591801 / 59.343245 | 0.000000 / 59.252451 / 40.747549 | 1632 | 0 |
| p15_s4 | slack3 | 0.096670 / 45.258861 / 54.644468 | 0.000000 / 58.491723 / 41.508277 | 1631 | 1 |
| p15_s4 | ratio20 | 0.095345 / 39.939708 / 59.964947 | 0.061125 / 57.090465 / 42.848411 | 3272 | 0 |
| p15_s4 | stress | 0.049587 / 43.924702 / 56.025712 | 0.000000 / 56.746566 / 43.253434 | 3726 | 1182 |
| flat_s1 | C0 | 12.231524 / 53.572460 / 34.196016 | 31.426814 / 38.437884 / 30.135301 | 1626 | 6 |
| flat_s1 | slack3 | 14.560687 / 53.445757 / 31.993555 | 18.285714 / 47.346939 / 34.367347 | 1225 | 407 |
| flat_s1 | ratio20 | 10.831464 / 53.304823 / 35.863713 | 39.039409 / 32.543103 / 28.417488 | 3248 | 24 |
| flat_s1 | stress | 13.050505 / 52.898072 / 34.051423 | 31.547242 / 38.871275 / 29.581484 | 3159 | 1749 |
| flat_s2 | C0 | 33.188510 / 48.182737 / 18.628753 | 48.366432 / 32.351057 / 19.282511 | 1561 | 71 |
| flat_s2 | slack3 | 34.277121 / 47.194415 / 18.528464 | 36.744639 / 42.397661 / 20.857700 | 1026 | 606 |
| flat_s2 | ratio20 | 31.463825 / 49.552720 / 18.983455 | 56.548788 / 26.064178 / 17.387033 | 3054 | 218 |
| flat_s2 | stress | 33.190083 / 48.073462 / 18.736455 | 43.183817 / 36.807388 / 20.008795 | 2274 | 2634 |
| flat_s3 | C0 | 28.803406 / 52.957564 / 18.239030 | 46.902107 / 34.944238 / 18.153656 | 1614 | 18 |
| flat_s3 | slack3 | 29.669173 / 52.019334 / 18.311493 | 32.570906 / 46.843550 / 20.585544 | 1093 | 539 |
| flat_s3 | ratio20 | 26.612451 / 55.405216 / 17.982333 | 55.751938 / 28.682171 / 15.565891 | 3225 | 47 |
| flat_s3 | stress | 30.220386 / 51.869605 / 17.910009 | 47.328520 / 35.306859 / 17.364621 | 2771 | 2137 |
| madqn_s1 | C0 | 27.614030 / 49.515012 / 22.870958 | 33.918495 / 41.692790 / 24.388715 | 1595 | 37 |
| madqn_s1 | slack3 | 31.108485 / 45.654135 / 23.237379 | 28.689276 / 47.112741 / 24.197984 | 1091 | 541 |
| madqn_s1 | ratio20 | 24.733595 / 52.584128 / 22.682277 | 39.943253 / 36.759142 / 23.297604 | 3172 | 100 |
| madqn_s1 | stress | 25.388430 / 52.247934 / 22.363636 | 34.175277 / 42.862610 / 22.962113 | 2613 | 2295 |
| madqn_s2 | C0 | 21.580543 / 59.177252 / 19.242206 | 34.227749 / 43.520942 / 22.251309 | 1528 | 104 |
| madqn_s2 | slack3 | 22.618690 / 58.096670 / 19.284640 | 26.286765 / 52.113971 / 21.599265 | 1088 | 544 |
| madqn_s2 | ratio20 | 19.737801 / 60.008413 / 20.253786 | 38.425617 / 37.625083 / 23.949300 | 2998 | 274 |
| madqn_s2 | stress | 20.446281 / 60.058770 / 19.494949 | 33.228594 / 44.108405 / 22.663001 | 2546 | 2362 |
| madqn_s3 | C0 | 35.304561 / 42.749711 / 21.945727 | 46.903226 / 33.548387 / 19.548387 | 1550 | 82 |
| madqn_s3 | slack3 | 37.684211 / 39.793770 / 22.522019 | 38.761239 / 42.057942 / 19.180819 | 1001 | 631 |
| madqn_s3 | ratio20 | 33.882501 / 45.294448 / 20.823051 | 51.484829 / 30.019367 / 18.495804 | 3098 | 174 |
| madqn_s3 | stress | 35.250689 / 42.510560 / 22.238751 | 44.495798 / 36.050420 / 19.453782 | 2380 | 2528 |

## Training-time observables (reporting only; beta not adjusted)

Official `runs_p15/seed{1-4}/training.jsonl` and `logs/train8k/*` were searched for `g_KL`, `g_PPO`, and `grad_ratio`. **None of those fields were logged.** The calibration statistic (actor-only ||grad KL|| / ||grad L_PPO_policy||) is therefore **not available as a training-time series**. The `ratio` field in `training.jsonl` is the PPO importance-sampling ratio, not a gradient ratio.

Available official training scalars (mean over the 10 agents), all finite; beta remained 0.020537156734731235:

| Seed | slots=2000 eft_kl / actor_grad_norm | 4000 | 6000 | 8000 |
|------|-------------------------------------|------|------|------|
| 1 | 0.089691 / 0.210102 | 0.044838 / 0.161283 | 0.131938 / 0.259115 | 0.147889 / 0.215576 |
| 2 | 0.039628 / 0.199629 | 0.045117 / 0.156132 | 0.072752 / 0.164346 | 0.056163 / 0.188253 |
| 3 | 0.053545 / 0.211796 | 0.091828 / 0.200811 | 0.084325 / 0.197097 | 0.070889 / 0.149944 |
| 4 | 0.041337 / 0.208356 | 0.087446 / 0.189747 | 0.059520 / 0.190692 | 0.073723 / 0.244369 |

More digits at 8000: seed 1 eft_kl=0.14788944029543866 actor_grad_norm=0.21557557098257046; seed 2 0.05616349893046442 / 0.18825287463764348; seed 3 0.07088905522321212 / 0.14994375010331476; seed 4 0.07372275633682271 / 0.24436939778427277.

`eft_kl` is the logged constraint value. `actor_grad_norm` is the total actor gradient after L_PPO + beta*KL, not the unscaled split used to set beta. These figures are diagnostic only.

## Cost and wall times (Asia/Shanghai)

Training (fresh init, CUDA, 8000 slots): started 14:58:56, finished 15:41:13.

| Seed | Exit | Wall (s) | complete.json seconds |
|------|------|----------|----------------------|
| 1 | 0 | 625.2518000602722 | 620.7080586000811 |
| 2 | 0 | 635.5811386108398 | 631.4435411999002 |
| 3 | 0 | 640.2169914245605 | 635.9310874000657 |
| 4 | 0 | 635.4754929542542 | 631.3684365998488 |

Eval (48 jobs, same-input 22001-22020): started 16:47:45, finished 18:26:23, wall 1 h 38 min 38 s. Sum of per-job dt_seconds = 5914.619832992554 s. Traces for four scenario blocks were generated first (each with 20 test_seed_*.json); 21001 and 23001 were not written.

| Group | Jobs | Typical dt |
|-------|------|------------|
| EFT rule + Cloud-Greedy | 8/8 ok | 28-48 s |
| P15 seeds 1-4 | 16/16 ok | 183-304 s |
| Flat-MAPPO seeds 1-3 | 12/12 ok | 77-120 s |
| Adapted MADQN seeds 1-3 (CPU) | 12/12 ok | 31-48 s |

CDC values in the tables above are the official per-episode mean cost metric already used in prior rounds; they do not replace WSR_w.

## Paths and artefacts

- Official aggregate: `data/revision_runs_20261024/p15_eft_kl_20261113/evals_8k_22001/aggregate/` (`GATE_VERDICT.*`, `independent_recompute.json` A=B check, `input_digest_equality.json`, `per_episode.json`)
- Standalone independent recompute (no import of the aggregator): `.../evals_8k_22001/independent_recompute/`
- Frozen traces: `frozen_traces/settingC_22001-22020{,_slack3,_ratio20,_stress}` only
- Checkpoints left as trained; not overwritten

## Stop

Development gate failed. Full negative result recorded. Blind ranges 21001-21020 and 23001-23020 stay sealed. Manuscript repair is not started.
