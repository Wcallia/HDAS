# Small validation protocol v1 — frozen before formal runs

## Scope

General Mesh; N=10, M=4, one cloud, eight tasks/DAG; arrival ratio 10 per
200 slots; 8000 training environment steps; one environment per run; CPU,
one Torch thread, 15 PPO epochs, one minibatch, GRU chunk length 10. All remaining
arguments are serialized in each manifest. Training seeds 1/2/3 are independent
initializations and trajectories. Same seed labels do not establish paired
external workload/channel traces. Three isolated processes may execute runs
concurrently without sharing RNG or checkpoints.

Cases: full; Flat (no DAG fusion, no meta, no modulation, ordinary global critic);
no DAG encoding; no temporal encoder (GRU, historically called LSTM); no attention
(actor singleton projection and critic cross-agent attention); no GRC (global
weight 1, regional weight 0); no hierarchy (no meta/modulation, fixed alpha 0.5,
GRC retained). All seven share physical/DAG masks, fallback, reward shaping,
resource allocation, observations, cloud access rule and environment settings.
This matched Flat differs from the historical Flat with shaping/DAG mask disabled.
An ablation can improve some metrics; the study does not assume full must win.

## Checkpoint and evaluation

Use the final 8000-step checkpoint, selected independently of test outcomes.
Save all actors, critics, value normalizers, meta weights, optimizers and RNG.
Do not use a training-window aggregate as a test score. Evaluation creates fresh
objects and loads actor/meta weights; uses eval mode, torch.no_grad, deterministic
argmax actions, zero initial GRU state, actual per-agent graph and masks. There
are no optimizer calls. Checkpoint hashes are verified before and after tests.

Each checkpoint gets five fresh test environments with seeds 10001–10005.
Admissions occur at slots 1..200, then stop. Drain to the latest admitted
workflow's absolute deadline plus one slot. A 2000-slot guard fails loudly if
insufficient; it never silently truncates the cohort. Deadlines are generated
before placement, remain unchanged, and equal create_time + relative deadline.
An isolated RNG stream freezes workflow arrivals/DAG attributes across methods.
Mobility/channel draws are not claimed to be perfectly paired because remaining
environment code shares RNG calls with policy-dependent operations.

WSR = on-time completed admitted workflows / all admitted workflows, in percent.
Failed, late and unfinished workflows remain in the denominator. AMS = mean
makespan of all completed workflows (late completions included), seconds.
CDC = mean sum of predecessor output KB crossing distinct nonnegative placement
labels, over the same completed set. CDC is a placement-based proxy, not a link
traffic measurement. Report cohort counts and conditional-mean selection risk.
Store all per-workflow task statuses, start/finish times, placement, DAG edges,
data sizes and deadlines; also every test action, alpha and runtime repair.

Aggregate workflows over the five test episodes to get ONE result per independent
training seed. Report mean and sample SD over the three training seeds. Five
episodes are not five additional training replicates. Welch two-sided tests use
the three seed values (Mann–Whitney for constant/tied WSR); report raw p and
Holm adjustment over 18 comparisons, effects and uncertainty. No significance
judgment from mean differences versus SD. With only one training seed, inferential
comparisons and between-training SD are unavailable.

## Interpretation limits

These are diagnostic runs under the existing simulator. Local/remote completion
time semantics, dependency-transfer delays, fixed upload size, meta correlation
loss and auxiliary beta role have not been validated or redesigned. Finishing
this study does not clear those manuscript concerns. Actor singleton attention
does not perform nontrivial token selection. Historical Tables IV–V have different
training/evaluation and method definitions; display them for reference, never
interpret a numerical difference as a measured improvement caused by this patch.

## Runtime gate

Measure actual 200/400-step pilot training with full PPO and output collection.
Use the optimized CPU seconds/step, multiply by 168000 total steps, add 50%
training margin and 90 seconds evaluation allowance per run. If this serial
estimate exceeds six hours, execute seed 1 only and stop for the user's decision.
Benchmark seeds 991/992 never enter the formal results.
