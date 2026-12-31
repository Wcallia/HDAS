"""Heuristic-only sweep of opt-in edge-cloud realism settings (no RL training).

Every run uses tools/revision_experiment.py evaluate --baseline (case-full env flags,
test seeds 10001-10005, fixed admitted cohort) plus the setting's extra env flags.
"""
import argparse, itertools, json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HEURISTICS = ['all_local', 'all_edge_nearest', 'all_cloud', 'random', 'eft_greedy', 'least_loaded']
COMMON = '--assign_before_decision --cdc_count_cloud_transfer --cloud_requires_edge_uplink'


def settings():
    out = {'S00_legacy_abd': '--assign_before_decision',
           'S01_common_only': COMMON}
    for f, k, bw in itertools.product((50, 20), (2, 4, 8), (50, 100, 200)):
        out[f'f{f}_K{k}_bw{bw}'] = f'{COMMON} --cloud_freq {f} --cloud_max_concurrency {k} --cloud_backhaul_mbps {bw}'
    return out


def run(root, name, flags, h):
    out = root / name / h
    if (out / 'evaluation' / 'summary.json').exists():
        return
    cmd = [sys.executable, 'tools/revision_experiment.py', 'evaluate', '--baseline', h, '--seed', '1',
           '--output', str(out), f'--env_flags={flags}']
    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'run.log', 'w') as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--only', default='')
    a = ap.parse_args()
    S = settings()
    if a.only:
        S = {k: v for k, v in S.items() if k in a.only.split(',')}
    a.root.mkdir(parents=True, exist_ok=True)
    (a.root / 'settings.json').write_text(json.dumps(S, indent=2))
    jobs = [(n, f, h) for n, f in S.items() for h in HEURISTICS]
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(lambda j: run(a.root, *j), jobs))
    print('SWEEP_DONE', len(jobs))

