#!/usr/bin/env python3
"""Call ANY time during runner: shows current progress + Mann-Whitney result."""
import json, sys
from pathlib import Path
import numpy as np
from scipy import stats

OUT_DIR = Path('/root/autodl-tmp/boltz_rerun')
PROGRESS = OUT_DIR / 'progress.json'

def main():
    print('='*60)
    if PROGRESS.exists():
        p = json.load(open(PROGRESS))
        print(f'Progress: {p["n_done"]}/{p["n_total"]} ({100*p["frac"]:.1f}%)')
        print(f'Elapsed: {p["elapsed_min"]} min, ETA: {p["eta_min"]} min ({p["eta_finish"]})')
    else:
        print('No progress.json yet')
    print('='*60)
    
    results = []
    for vd in (OUT_DIR / 'variants').glob('*/result.json'):
        try: results.append(json.load(open(vd)))
        except: pass
    
    case_d = [r['abs_delta_iptm'] for r in results 
              if r['group']=='CASE' and r.get('abs_delta_iptm') is not None]
    ctrl_d = [r['abs_delta_iptm'] for r in results 
              if r['group']=='CONTROL' and r.get('abs_delta_iptm') is not None]
    
    print(f'\nCASE     completed: {len(case_d)}')
    print(f'CONTROL  completed: {len(ctrl_d)}')
    
    if len(case_d) < 5 or len(ctrl_d) < 5:
        print('\nNot enough data for stats yet (need >=5 each group)')
        return
    
    u, p = stats.mannwhitneyu(case_d, ctrl_d, alternative='greater')
    pooled_std = np.sqrt(0.5*(np.var(case_d)+np.var(ctrl_d)))
    cohen_d = (np.mean(case_d) - np.mean(ctrl_d)) / max(pooled_std, 1e-9)
    
    print(f'\n--- Mann-Whitney U test (one-sided: case > control) ---')
    print(f'  median |Δ-ipTM|:  case={np.median(case_d):.4f}, ctrl={np.median(ctrl_d):.4f}')
    print(f'  mean   |Δ-ipTM|:  case={np.mean(case_d):.4f},   ctrl={np.mean(ctrl_d):.4f}')
    print(f'  U statistic:      {u:.1f}')
    print(f'  p (one-sided):    {p:.4g}')
    print(f'  Cohen\'s d:        {cohen_d:.3f}')
    
    # Bootstrap CI on median difference
    rng = np.random.default_rng(42)
    diffs = []
    for _ in range(5000):
        bc = rng.choice(case_d, len(case_d), replace=True)
        bk = rng.choice(ctrl_d, len(ctrl_d), replace=True)
        diffs.append(np.median(bc) - np.median(bk))
    print(f'  Bootstrap 95% CI median diff: '
          f'[{np.percentile(diffs,2.5):+.4f}, {np.percentile(diffs,97.5):+.4f}]')
    
    print('\n--- Verdict ---')
    if p < 0.001: print('  *** STRONGLY SIGNIFICANT (p<0.001), NM defendable')
    elif p < 0.01: print('  ** SIGNIFICANT (p<0.01)')
    elif p < 0.05: print('  * Marginal (p<0.05), consider extending sample')
    else: print('  n.s. Trend not yet evident')

if __name__ == '__main__':
    main()
