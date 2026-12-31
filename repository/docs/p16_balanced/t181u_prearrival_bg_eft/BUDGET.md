# t181u budget and resource plan

Timezone: Asia/Shanghai (UTC+8). Prior cost basis: official t178 wall times for 200-episode A jobs (same official evaluate, skip-visual later applied in t178).

## Prior official per-episode cost (t178, 200 ep)
- A slack3: about 4376-4518 s total, about 22 s/episode
- A stress: about 5590-6186 s total, about 28-31 s/episode
- heft slack3: about 75 s total; heft stress: about 94 s total

## This experiment
N=40; scenes slack3 and stress; jobs = 8 original A + 8 intervention (A-like cost) + 2 EFT (cheap) = 18.
A-like work estimate: 4 checkpoints * (40*22 + 40*31) = 8480 s of serial A-like time, times 2 for intervention = 16960 s, plus two EFT jobs (negligible, under 1 minute each at this N).
EVAL_WORKERS=4: wall clock about 16960/4 = 4240 s, about 1.2 h of compute overlap, plus job start/copy/IO and two EFT jobs. Conservative planning window: 1.5-2.5 h. EVAL_JOB_CAP_S=28800 (same official cap).
If a worker is reduced to 2 to protect another job, wall about 3-3.5 h.

## Machine resources (planning; a fresh snapshot is taken at launch)
Do not interfere with 189.21. If 189.21 is running, lower concurrency or wait; do not kill it.
Previous snapshot around 2026-11-21 11:39 Asia/Shanghai: RTX 5070 Ti about 3137/16303 MiB, 7% util, no 189.21 Python/eval; RAM about 14.5/47.1 GB free; D: about 157 GB free; E: about 106 GB free.
Raw traces + 18 evaluation directories for N=40 on two scenes should be well under 20 GB. Keep raw data on D:\hdas_t181u\p16_dev_prearrival_27001_20261121. Do not copy tens of GB onto E:. Project markdown, scripts, compact evidence, and a pointer stay in the current repo.

Interpreter: D:\python\python.exe. Site-packages from HDAS_20261021\.venv_hdas\Lib\site-packages via PYTHONPATH only; do not install into the shared interpreter.

Skip visual: HDAS_T178U_SKIP_VISUAL_RENDER=1 (existing t178 display-only patch).

## Mid-run policy
No result-driven stopping. Job-level resume of already-complete official t181 dests is allowed; partial/failed dests are not overwritten. After a long run starts, report freeze SHA, N, output path, PIDs, and status; do not empty-wait the full wall clock in one assistant turn.
