"""Leave-one-out ablation of H-DAS best config under --preset settingC. Queue runner, N parallel workers."""
import subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); from presets import PRESETS
ROOT = Path(__file__).resolve().parents[1]
R = (ROOT / '..' / '..' / 'data' / 'revision_runs_20261024' / 'ablation_settingC').resolve(); (R / 'logs').mkdir(parents=True, exist_ok=True)
MOD = '--modulation_mode learned --modulation_scale 1.0'; CT = '--comp_threshold_mode relative_eft'; EFT = '--eft_prior learned --eft_beta_init 1.0'
FULL = f'{CT} {MOD} {EFT}'
V = [  # priority order
    ('no_meta', 'full', FULL + ' --no_meta_controller --fixed_alpha_cloud 0.5'),
    ('no_mod', 'full', f'{CT} {EFT} --no_policy_modulation'),
    ('no_eft', 'full', f'{CT} {MOD}'),
    ('no_hcritic', 'full', FULL + ' --no_hierarchical_critic'),
    ('no_gat', 'full', FULL + ' --no_gnn_fusion'),
    ('no_mask', 'full', FULL + ' --no_dag_mask'),
    ('no_temporal', 'full', FULL + ' --no_temporal_encoder'),
    ('no_attention', 'full', FULL + ' --no_attention'),
    ('flat_plus_mask', 'flat_with_mask', ''),
]
def run(job):
    name, case, extra = job[0]; s = job[1]; out = R / f'{name}_seed{s}'
    if (out / 'evaluation' / 'summary.json').exists(): return
    flags = f"{PRESETS['settingC']} {extra}".strip()
    with open(R / 'logs' / f'{name}_seed{s}.out', 'a') as lo:
        if not (out / 'complete.json').exists():
            r = subprocess.run([sys.executable, 'tools/revision_experiment.py', 'train', '--case', case, '--seed', str(s),
                                '--steps', '24000', '--output', str(out), f'--env_flags={flags}'], stdout=lo, stderr=subprocess.STDOUT, cwd=ROOT)
            if r.returncode: return
        subprocess.run([sys.executable, 'tools/revision_experiment.py', 'evaluate', '--output', str(out)], stdout=lo, stderr=subprocess.STDOUT, cwd=ROOT)
jobs = [(v, s) for v in V for s in (1, 2, 3)]
with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 9) as ex: list(ex.map(run, jobs))

