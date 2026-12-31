# t181u development-set paired replay protocol (pre-registered).
# Freeze this document before generating 27001-27040 traces or viewing new results.

Title: t181u pre-arrival background EFT placement paired replay
Date frozen: written at freeze commit time (Asia/Shanghai, UTC+8)
Branch: exp/p16-a-n200-26001-20261120
Repo: code/c0_r1_p0_20261103
This is a development experiment, not a P16 official acceptance gate.
Historical judgments remain frozen: P16 B-arm FAIL, P14/P15 FAIL, t163u 25001-25020 FAIL, t178u 26001-26200 official A n=200 FAIL.
26001-26200 is hypothesis source only (t180 localization: slack3 lag vs EFT; pre-arrival unbound forks). It is not a development or confirmation set.
21001-21020 and 23001-23020 remain sealed. 25001-25020 and 24001-24020 must not pose as new.
stash@{0}, tex, unrelated 189.21, and prior FAIL records are not modified. No training and no parameter expansion in the primary step.

## Goal
On a newly registered unused development input range, with frozen official A1-A4 checkpoints (8000 slots) and the frozen EFT rule (min_eft_placement_action), test whether replacing only those background jobs that are actually submitted before the first DAG arrival with EFT placement changes slack3 WSR, using stress as a contrast scene.

Arms on each identical input:
- original A (A_s1-A_s4), hooks in observe mode (read-only)
- original EFT (heft / min-EFT, shared across checkpoints), hooks in observe mode
- intervention I (per checkpoint): only pre-first-DAG actual background submits use frozen EFT for placement; from first DAG arrival onward, original A. Hooks in intervene mode.

Do not convert all unbound actions to idle. Do not change real DAG tasks, admission, generation, or scoring. Do not add binds (bind would consume _sample_task_type). Do not advance the actor/RNN except as official evaluate already does.

## Same-slot arrival vs submit
Official MecWorld.step, with --assign_before_decision as in official manifests:
1) time += 1
2) unless this slot was already assigned by the previous slot's peek: generate (trace replay) then assign
3) update states; prepare/bind may create a background Task (this consumes task-type RNG once, as official)
4) decode official actions
5) t181 rewrite hook (after last update_agent_action_state, before local/edge/cloud_cost)
6) actual submits in cost/begin
7) process queues
8) if assign_before: peek time+=1, generate+assign next slot, time-=1

If the first DAG arrives at the start of slot T (generate at step 2), the first-arrival flag is set and snapshot is taken before that slot's submits. Those actions are not intervened, even if unbound.
If the first DAG is only admitted in the peek at the end of slot T = arrival_slot-1, slot T submits are still pre-arrival and may be intervened; the peek sets the flag and snapshot (after this slot's queue processing). Subsequent slots use original A.

## Logging
For every agent-slot: proposed A index, EFT substitute (when eligible), applied index, changed flag, inflight, owner kind, dag_bound.
Actual execution events: bind/submit/cancel/terminal (read-only wrap of ExecutionLifecycle.emit).
First-arrival snapshot: per-edge queue counts and remaining_computation (cycles) and remaining compute seconds; per-cloud batch_buffer / batch_processing remaining_computation (cycles), backhaul_mbps, _link_free_t (seconds), backlog seconds = max(0, _link_free_t - now_t), now_t = slot * slot_time. Units recorded in the snapshot.
Counts: number of placements actually changed and number of slots with at least one change, per episode and aggregated.

## Inputs
N = 40 independent input blocks, test seeds 27001-27040 inclusive, scenes slack3 and stress only (C0 and ratio20 are not in this experiment).
Selection rationale is in SEED_AUDIT.md. The range is the first conventional thousand-start window after 26200 and after used generator 26931 that the accessible-range audit found unused. Stream-offset collisions were checked against occupied identities; 27001-26931 = 70 is not a difference of official offsets.
Full N, no result-driven stopping, no mid-run N change, no seed picking from outcomes.
Traces generated only after the freeze commit, with official tools/generate_workflow_traces.py --preset settingC and scene (deadline_slack, dag_num_tasks, dag_ratio). Generator hashes are frozen; trace content hashes are recorded immediately after generation and before analysis of WSR.

Optional regression (not part of the 27001 official comparison, must not overwrite t163u/t178 dirs): 1-episode null vs observe on an already-used seed (25001 slack3 official traces, copied into a scratch dir). Null must match original A on actions/metrics within the same harness. Also synthetic unit tests (predicates, pairing unit, accounting, same-slot dummy, follow-up gate).

Visual skip: HDAS_T178U_SKIP_VISUAL_RENDER=1 remains the existing display-only patch in visualize.py; it is recorded, not modified.

## Frozen artefacts
A1-A4: official checkpoint_slots_8000 (actors, critics, vnrom_*, meta_controller, slots.txt) under p16_balanced_20261117/train/A_s{1-4}. Hashes in FREEZE_MANIFEST.json.
Official code hashed: tools/revision_experiment.py, onpolicy/utils/eft_rule_placement.py, onpolicy/envs/my/core.py, execution_lifecycle.py, workflow_trace.py, environment.py, tools/generate_workflow_traces.py, visualize.py.
t181 analysis/hooks/runner/tests hashed.
ValueNorm files are the official typo-named vnrom_agent*.pt in the same checkpoint directory.
Action selection remains deterministic argmax as official evaluate. EFT is frozen min_eft_placement_action (lowest index on ties).

## Pairing, averaging, intervals
Episode WSR = success/admitted (Fraction). Scenario WSR for a checkpoint on one input is that episode WSR. Report:
- four checkpoints separately: mean over N=40 of (WSR_I - WSR_A) and of (WSR_A - WSR_EFT)
- equal-weight mean of the four checkpoints
- per-input block dI_j = (1/4) sum_k (WSR_I[k,j] - WSR_A[k,j])
- per-input block dAE_j = (1/4) sum_k (WSR_A[k,j] - WSR_EFT[j]) with EFT shared
- two-sided 95% Student-t CI on the N block differences, df=N-1. Do not treat 4N records as independent. Shared EFT and cross-checkpoint correlation are explicit: the CI unit is the input block.

Also report whether original A-EFT slack3 lag reproduces on this new range (sign of 4-ckpt mean dAE, four checkpoint signs, and the CI). This is descriptive for the new development set, not a re-opening of t178.

Compare slack3 vs stress intervention effects (direction and size of 4-ckpt mean dI and CIs).

## Workflow alignment
Align by workflow_id within each episode (traces freeze ids). Report admitted / finish / deadline / ontime / late / fail / unfinished for each workflow. Common admission must be verified; mismatches are counted and break the accounting identity. Exclusive classes as in t180: success, late, failed, unfinished. Forward flips (e.g. late->success, failed/unfinished->success) and reverse flips are listed. Other non-success reclassifications are counted and never silently dropped.

Flip accounting identity: for common-admission episodes, (WSR_I - WSR_A) equals (success_I - success_A)/admitted, and the macro mean of episode differences equals the mean of these explained terms. Report how much of the macro d is accounted for by each flip type.

State-mediation vs causal language: first-arrival queue/remaining-compute/backhaul differences are a descriptive mediation check, not causal identification of occupancy as the unique mechanism.

## Pre-registered stop / conditional follow-up
Proceed to a separately frozen single-factor development optimization, then check benefit and cost on all four scenes, IF AND ONLY IF all of the following hold on slack3:
1. equal-weight 4-checkpoint mean of (I-A) is strictly greater than 0
2. all four checkpoint point means of (I-A) are strictly greater than 0 (repeated across training seeds)
3. the two-sided 95% paired t CI on the N input-block dI_j lies entirely above 0 (operationalization of "not small or unstable")
4. workflow-id flip accounting identity holds (common admission, other outcomes retained)
5. among slack3 episodes with at least one actual placement change, a majority have a non-zero first-arrival snapshot difference in at least one of {edge remaining_computation cycles sum, cloud remaining_computation cycles sum, cloud backhaul backlog seconds sum} between I and A

If any condition fails, record the result and end this hypothesis. No training. No expanding parameters. Stress is a pre-registered contrast, not a substitute gate; it is reported regardless.

If conditions hold, the follow-up is a new freeze (new protocol, hashes, no silent reuse of 27001 results as confirmation of the optimized model). This document does not pre-authorize training weights or a new checkpoint.

## Resources and outputs
Output root: D:\hdas_t181u\p16_dev_prearrival_27001_20261121 (raw traces, eval, logs). Project docs and compact evidence stay under docs/p16_balanced/t181u_prearrival_bg_eft/. A pointer file is placed under data/revision_runs_20261024/. Do not copy large raw logs onto E:.
Do not interfere with 189.21. EVAL_WORKERS=4, EVAL_JOB_CAP_S=28800, skip visual. Interpreter D:\python\python.exe with PYTHONPATH including the project and HDAS_20261021\.venv_hdas\Lib\site-packages (do not pip-install into shared D:\python).
Budget: BUDGET.md. Cost uses t178 official per-episode A wall times (slack3 ~22 s/ep, stress ~28-31 s/ep). N=40, 8 A-like + 8 I-like jobs plus 2 cheap EFT jobs; 4 workers, expected wall about 1.5-2.5 h, RAM/GPU similar to a single official A eval.

## Integrity
Official evaluate is unmodified. Hooks live only in this t181 package. After the run: report placement-change counts, resource evidence, hashes, script tests, Git SHA of freeze and of the final report commit. Do not invent numbers. If a genuine unresolvable ambiguity or budget gap appears, report the specific gap; do not refuse the authorized instrumented replay because official 26001 logs lacked queue fields.
