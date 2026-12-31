"""Run the seven-case / three-training-seed study in three isolated CPU processes."""
import argparse
import concurrent.futures
import json
import subprocess
import sys
import time
from pathlib import Path
from revision_experiment import CASES, dump


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    pilot = json.loads((root / 'benchmark_cpu_sparse' / 'complete.json').read_text())
    seconds_per_step = pilot['seconds'] / pilot['steps']
    # Conservative serial estimate, even though three isolated processes are used.
    estimate = 1.5 * seconds_per_step * 8000 * 21 + 21 * 90
    seeds = [1] if estimate > 6 * 3600 else [1, 2, 3]
    plan = dict(seconds_per_step=seconds_per_step, safety_factor=1.5,
        serial_upper_estimate_hours=estimate / 3600, test_allowance_seconds_per_run=90,
        training_seeds=seeds, test_seeds=[10001,10002,10003,10004,10005], workers=args.workers,
        steps_per_run=8000, cases=list(CASES), started_unix=time.time())
    dump(root / 'execution_plan.json', plan)
    print('PLAN', json.dumps(plan), flush=True)
    script = Path(__file__).with_name('revision_experiment.py').resolve()
    log_dir = root / 'run_logs'
    log_dir.mkdir(exist_ok=True)

    def job(case, seed):
        target = root / f'{case}_seed{seed}'
        for mode in ('train', 'evaluate'):
            if mode == 'train' and (target / 'complete.json').exists():
                continue
            if mode == 'evaluate' and (target / 'evaluation' / 'summary.json').exists():
                continue
            command = [sys.executable, str(script), mode, '--case', case, '--seed', str(seed),
                       '--steps', '8000', '--device', 'cpu', '--output', str(target)]
            with (log_dir / f'{case}_seed{seed}_{mode}.log').open('w', encoding='utf-8') as f:
                result = subprocess.run(command, stdout=f, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f'{case} seed{seed} {mode} failed; inspect log')
        return dict(case=case, seed=seed, completed_unix=time.time())

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = [pool.submit(job, case, seed) for seed in seeds for case in CASES]
        for future in concurrent.futures.as_completed(pending):
            row = future.result()
            results.append(row)
            dump(root / 'suite_progress.json', results)
            print('FINISHED', json.dumps(row), flush=True)
    dump(root / 'suite_complete.json', dict(runs=results, elapsed_seconds=time.time()-plan['started_unix']))


if __name__ == '__main__':
    main()
