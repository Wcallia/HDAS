"""Recalib step 1: training-free calibration sweep (setting A + fix_cloud_load_obs + fix_edge_queue + one knob)."""
import json, subprocess, sys, itertools
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
R = Path(__file__).resolve().parents[2] / '..' / 'data' / 'revision_runs_20261024' / 'recalib' / 'sweep'
R = R.resolve(); R.mkdir(parents=True, exist_ok=True)
BASE = ('--cloud_freq 20 --cloud_max_concurrency 4 --cloud_backhaul_mbps 50 --assign_before_decision '
        '--cdc_count_cloud_transfer --cloud_requires_edge_uplink --fix_cloud_load_obs --fix_edge_queue')
SETTINGS = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {
    'base': '',
    'arr0.0375': '--dag_ratio 7.5', 'arr0.025': '--dag_ratio 5',
    'dag6': '--dag_num_tasks 6',
    'slack7.5': '--deadline_slack 7.5', 'slack10': '--deadline_slack 10',
    'edge4-10': '--edge_freq_min 4',
    'cloud50': '--cloud_freq 50', 'K8': '--cloud_max_concurrency 8', 'bh100': '--cloud_backhaul_mbps 100',
    'cloud50_K8': '--cloud_freq 50 --cloud_max_concurrency 8',
    'cloud50_slack7.5': '--cloud_freq 50 --deadline_slack 7.5',
    'cloud50_arr0.0375': '--cloud_freq 50 --dag_ratio 7.5',
}
POL = ['heft', 'cloud_greedy', 'all_edge_nearest', 'eft_greedy', 'all_local', 'all_cloud', 'random', 'least_loaded']
def run(sp):
    s, p = sp; out = R / s / p
    if (out / 'evaluation' / 'summary.json').exists(): return
    flags = (BASE + ' ' + SETTINGS[s]).strip()
    # later duplicate flags override earlier (argparse), so knob overrides base
    r = subprocess.run([sys.executable, 'tools/revision_experiment.py', 'evaluate', '--baseline', p,
                        f'--env_flags={flags}', '--output', str(out)], capture_output=True, text=True)
    if r.returncode: print('FAIL', s, p, r.stderr[-400:], flush=True)
with ThreadPoolExecutor(8) as ex: list(ex.map(run, itertools.product(SETTINGS, POL)))
rows = {}
for s in SETTINGS:
    for p in POL:
        f = R / s / p / 'evaluation' / 'summary.json'
        if f.exists():
            d = json.loads(f.read_text()); a = d['action_distribution_pct']
            rows.setdefault(s, {})[p] = dict(WSR=d['WSR'], AMS=d['AMS'], adm=d['admitted'],
                local=a['0'], edge=a['1'] + a['2'] + a['3'] + a['4'], cloud=a['5'])
(R / 'sweep.json').write_text(json.dumps(dict(base=BASE, settings=SETTINGS, rows=rows), indent=1))
L = ['| setting | ' + ' | '.join(POL) + ' | HEFT mix L/E/C |', '|' + '---|' * (len(POL) + 2)]
for s, v in rows.items():
    h = v.get('heft', {})
    L.append(f'| {s} `{SETTINGS[s]}` | ' + ' | '.join(f"{v[p]['WSR']:.0f}" if p in v else '-' for p in POL)
             + f" | {h.get('local',0):.0f}/{h.get('edge',0):.0f}/{h.get('cloud',0):.0f} |")
(R / 'sweep_table.md').write_text('WSR % (5 eval episodes, seeds 10001-10005)\n\n' + '\n'.join(L) + '\n')
print('\n'.join(L))

