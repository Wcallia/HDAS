# Frozen evaluation scenarios (P1 pilot)

**Committed before any H-DAS P1 training.** No scene selection from H-DAS scores.
Code base: `352f102` + P1 decision_mask commits on `exp/p1-decision-mask-20261103`.

Machine-readable: `data/.../p1_pilot_20261103/scenarios/SCENARIOS_FROZEN.json`

## Scenarios (all reported; no filtering)

| ID | Kind | Key params | Eval |
|----|------|------------|------|
| **C0** | Frozen trace `settingC_10041-10060` | slack=10, tasks=8, C0-R1, assign_before_decision | 20 ep seeds 10041–60 |
| **slack3** | Live | slack=3, tasks=8, dag_ratio=10 | same seeds |
| **ratio20** | Live | slack=10, tasks=8, dag_ratio=20 | same seeds |
| **stress** | Live | slack=3, tasks=12, dag_ratio=20 | same seeds |

Metrics per method: WSR_ep_mean, WSR_pooled, AMS, CDC, admitted, unfinished, n_episodes=20.

## Pilot protocol (pre-declared)
- Arms: `hdas_original` vs `hdas_decision_mask` (`--p1_actor_decision_mask`)
- Seeds: **1, 2**; budget **8000** env slots; checkpoints **2000/4000/6000/8000**
- Primary: final 8k checkpoint **WSR_ep_mean on C0**; other scenarios exploratory if cheap
- Only diff: decision_mask; reward/obs/network/resources/C0-R1 unchanged
