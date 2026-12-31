"""Comprehensive audit and verification script for P16 64-job evaluation results.
Audits 1280 episodes, extracts bit-exact provenance, checks input consistency,
and computes both Macro-average (pre-registered protocol) and Micro-average metrics.
"""
from collections import defaultdict
from fractions import Fraction
import gzip
import json
import math
import os
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
DOC = HERE.parent
ROOT = DOC.parents[1]
ACTUAL = HERE / "actual_restart3"
EVAL_DIR = ACTUAL / "eval"

def load(p):
    return json.loads(p.read_text(encoding='utf-8'))

def dump(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')

def audit():
    print("=== 1. EXTRACTING ALL 1280 EPISODES FROM 64 JOBS ===")
    episodes_1280 = []
    paired_exo = {}
    mismatched_exo = []
    
    # Structure: data_macro[method_key][scenario] = list of 20 fractions
    # Structure: data_micro[method_key][scenario] = (total_success, total_admitted)
    data_macro = defaultdict(lambda: defaultdict(list))
    data_micro = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    
    # AMS and CDC
    data_ams = defaultdict(lambda: defaultdict(list))
    data_cdc = defaultdict(lambda: defaultdict(list))
    
    job_dirs = sorted([d for d in EVAL_DIR.iterdir() if d.is_dir()])
    assert len(job_dirs) == 64, f"Expected 64 eval directories, got {len(job_dirs)}"
    
    for d in job_dirs:
        name = d.name
        sum_p = d / 'summary.json'
        assert sum_p.exists(), f"Missing summary.json in {name}"
        s = load(sum_p)
        prov = load(d / 'provenance.json')
        
        parts = name.split('_')
        sc = parts[-1]
        method_key = '_'.join(parts[:-1])
        
        eps = s['episodes']
        assert len(eps) == 20, f"Expected 20 episodes in {name}, got {len(eps)}"
        
        for ep in eps:
            ts = ep['test_seed']
            adm = ep['admitted']
            succ = ep['success']
            fwsr = Fraction(succ, adm)
            exo = ep['exo_trail_sha256']
            
            # Check paired input consistency across all methods for the same (scenario, test_seed)
            pair_key = f"{sc}_{ts}"
            if pair_key in paired_exo:
                if paired_exo[pair_key] != exo:
                    mismatched_exo.append((name, pair_key, exo, paired_exo[pair_key]))
            else:
                paired_exo[pair_key] = exo
                
            row = {
                'job': name,
                'method': method_key,
                'scenario': sc,
                'test_seed': ts,
                'admitted': adm,
                'success': succ,
                'completed': ep.get('completed'),
                'failed': ep.get('failed'),
                'late': ep.get('late'),
                'unfinished': ep.get('unfinished'),
                'WSR_fraction': str(fwsr),
                'WSR_float': float(fwsr) * 100,
                'AMS': ep.get('AMS'),
                'CDC': ep.get('CDC'),
                'exo_trail_sha256': exo
            }
            episodes_1280.append(row)
            
            data_macro[method_key][sc].append(fwsr)
            data_micro[method_key][sc][0] += succ
            data_micro[method_key][sc][1] += adm
            if ep.get('AMS') is not None:
                data_ams[method_key][sc].append(ep['AMS'])
            if ep.get('CDC') is not None:
                data_cdc[method_key][sc].append(ep['CDC'])
                
    print(f"Total extracted episodes: {len(episodes_1280)}")
    print(f"Unique scenario-seed paired inputs: {len(paired_exo)} (Expected 80)")
    assert len(episodes_1280) == 1280
    assert len(paired_exo) == 80
    assert len(mismatched_exo) == 0, f"Found input mismatches: {mismatched_exo}"
    print("Input consistency: 100% BIT-EXACT PASS across all 64 jobs!")
    
    # Save 1280 episodes to disk
    dump(ACTUAL / 'episodes_1280.json', episodes_1280)
    
    # Save CSV format
    csv_lines = [
        "job,method,scenario,test_seed,admitted,success,completed,failed,late,unfinished,WSR_fraction,WSR_percent,AMS,CDC,exo_trail_sha256"
    ]
    for r in episodes_1280:
        csv_lines.append(
            f"{r['job']},{r['method']},{r['scenario']},{r['test_seed']},{r['admitted']},{r['success']},{r['completed']},{r['failed']},{r['late']},{r['unfinished']},{r['WSR_fraction']},{r['WSR_float']:.4f},{r['AMS'] if r['AMS'] is not None else ''},{r['CDC'] if r['CDC'] is not None else ''},{r['exo_trail_sha256']}"
        )
    (ACTUAL / 'episodes_1280.csv').write_text('\n'.join(csv_lines), encoding='utf-8')
    print("Saved episodes_1280.json and episodes_1280.csv successfully.")
    
    # === 2. COMPUTE BOTH PROTOCOL A (MACRO) AND PROTOCOL B (MICRO) ===
    print("\n=== 2. EXACT COMPARISON OF STATISTICAL FORMULAS ===")
    scenarios = ["C0", "slack3", "ratio20", "stress"]
    
    methods_order = [
        "heft", "cloud_greedy",
        "A_s1", "A_s2", "A_s3", "A_s4",
        "B_s1", "B_s2", "B_s3", "B_s4",
        "flat_s1", "flat_s2", "flat_s3",
        "madqn_s1", "madqn_s2", "madqn_s3"
    ]
    
    table_comparison = {}
    macro_per_method_sc = {}
    micro_per_method_sc = {}
    macro_overall = {}
    micro_overall = {}
    
    for m in methods_order:
        macro_sc_vals = {}
        micro_sc_vals = {}
        for sc in scenarios:
            # Protocol A (Macro): mean of 20 fractions
            frac_list = data_macro[m][sc]
            m_sc = sum(frac_list) / 20
            macro_sc_vals[sc] = m_sc
            
            # Protocol B (Micro): sum(succ) / sum(adm)
            tot_succ, tot_adm = data_micro[m][sc]
            u_sc = Fraction(tot_succ, tot_adm)
            micro_sc_vals[sc] = u_sc
            
        macro_per_method_sc[m] = macro_sc_vals
        micro_per_method_sc[m] = micro_sc_vals
        
        # 4 scenarios equal weight (1/4 each)
        macro_tot = sum(macro_sc_vals.values()) / 4
        micro_tot = sum(micro_sc_vals.values()) / 4
        
        macro_overall[m] = macro_tot
        micro_overall[m] = micro_tot
        
        table_comparison[m] = {
            'macro_overall_fraction': str(macro_tot),
            'macro_overall_percent': float(macro_tot) * 100,
            'micro_overall_fraction': str(micro_tot),
            'micro_overall_percent': float(micro_tot) * 100,
            'difference_overall_percent': float(macro_tot - micro_tot) * 100,
            'macro_by_scenario': {sc: float(macro_sc_vals[sc]) * 100 for sc in scenarios},
            'micro_by_scenario': {sc: float(micro_sc_vals[sc]) * 100 for sc in scenarios},
        }

    # Macro vs Micro A-mean and B-mean
    a_macro_mean = sum(macro_overall[f'A_s{s}'] for s in range(1, 5)) / 4
    b_macro_mean = sum(macro_overall[f'B_s{s}'] for s in range(1, 5)) / 4
    b_minus_a_macro = b_macro_mean - a_macro_mean
    
    a_micro_mean = sum(micro_overall[f'A_s{s}'] for s in range(1, 5)) / 4
    b_micro_mean = sum(micro_overall[f'B_s{s}'] for s in range(1, 5)) / 4
    b_minus_a_micro = b_micro_mean - a_micro_mean

    # Per-seed differences
    seed_diff_macro = {s: macro_overall[f'B_s{s}'] - macro_overall[f'A_s{s}'] for s in range(1, 5)}
    seed_diff_micro = {s: micro_overall[f'B_s{s}'] - micro_overall[f'A_s{s}'] for s in range(1, 5)}
    
    # Scenario protection: B_mean - HEFT per scenario
    heft_macro_sc = macro_per_method_sc['heft']
    heft_micro_sc = micro_per_method_sc['heft']
    
    b_macro_sc_mean = {sc: sum(macro_per_method_sc[f'B_s{s}'][sc] for s in range(1, 5)) / 4 for sc in scenarios}
    b_micro_sc_mean = {sc: sum(micro_per_method_sc[f'B_s{s}'][sc] for s in range(1, 5)) / 4 for sc in scenarios}
    
    protect_macro = {sc: b_macro_sc_mean[sc] - heft_macro_sc[sc] for sc in scenarios}
    protect_micro = {sc: b_micro_sc_mean[sc] - heft_micro_sc[sc] for sc in scenarios}
    
    audit_results = {
        'table_comparison': table_comparison,
        'macro_protocol': {
            'A_mean_percent': float(a_macro_mean) * 100,
            'B_mean_percent': float(b_macro_mean) * 100,
            'B_minus_A_mean_percent': float(b_minus_a_macro) * 100,
            'B_minus_A_mean_fraction': str(b_minus_a_macro),
            'seed_diffs_percent': {s: float(seed_diff_macro[s]) * 100 for s in range(1, 5)},
            'seed_diffs_fraction': {s: str(seed_diff_macro[s]) for s in range(1, 5)},
            'protect_percent': {sc: float(protect_macro[sc]) * 100 for sc in scenarios},
            'protect_fraction': {sc: str(protect_macro[sc]) for sc in scenarios},
            'gates': {
                'B_minus_A': bool(b_minus_a_macro > 0 and sum(d > 0 for d in seed_diff_macro.values()) >= 3),
                'every_B_beats_all': bool(all(macro_overall[f'B_s{s}'] > b for s in range(1, 5) for b in [
                    macro_overall['heft'], macro_overall['cloud_greedy'],
                    max(macro_overall[f'flat_s{i}'] for i in (1, 2, 3)),
                    max(macro_overall[f'madqn_s{i}'] for i in (1, 2, 3))
                ])),
                'scenario_protection': bool(all(protect_macro[sc] >= Fraction(-2, 100) for sc in scenarios)),
                'input_consistency': True,
                'complete': True
            }
        },
        'micro_protocol': {
            'A_mean_percent': float(a_micro_mean) * 100,
            'B_mean_percent': float(b_micro_mean) * 100,
            'B_minus_A_mean_percent': float(b_minus_a_micro) * 100,
            'B_minus_A_mean_fraction': str(b_minus_a_micro),
            'seed_diffs_percent': {s: float(seed_diff_micro[s]) * 100 for s in range(1, 5)},
            'seed_diffs_fraction': {s: str(seed_diff_micro[s]) for s in range(1, 5)},
            'protect_percent': {sc: float(protect_micro[sc]) * 100 for sc in scenarios},
            'protect_fraction': {sc: str(protect_micro[sc]) for sc in scenarios},
            'gates': {
                'B_minus_A': bool(b_minus_a_micro > 0 and sum(d > 0 for d in seed_diff_micro.values()) >= 3),
                'every_B_beats_all': bool(all(micro_overall[f'B_s{s}'] > b for s in range(1, 5) for b in [
                    micro_overall['heft'], micro_overall['cloud_greedy'],
                    max(micro_overall[f'flat_s{i}'] for i in (1, 2, 3)),
                    max(micro_overall[f'madqn_s{i}'] for i in (1, 2, 3))
                ])),
                'scenario_protection': bool(all(protect_micro[sc] >= Fraction(-2, 100) for sc in scenarios)),
                'input_consistency': True,
                'complete': True
            }
        }
    }
    
    dump(ACTUAL / 'audit_recheck_results.json', audit_results)
    print("\nSaved audit_recheck_results.json successfully!")
    return audit_results

if __name__ == '__main__':
    audit()
