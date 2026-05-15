#!/usr/bin/env python3
"""Sensitivity to V5 threshold: re-stratify case using continuous V5 score."""
import json
from pathlib import Path
import numpy as np
from scipy import stats

OUT = Path('/root/autodl-tmp/boltz_rerun')
data = json.load(open(OUT / 'phylop_stratified_data.json'))['enriched_variants']

# Continuous V5 vs |Δ-ipTM|
v5 = np.array([d['v5_score'] for d in data])
y  = np.array([d['abs_delta_iptm'] for d in data])
r_p, p_p = stats.pearsonr(v5, y)
r_s, p_s = stats.spearmanr(v5, y)
print(f'V5 score vs |Δ-ipTM| correlation:')
print(f'  Pearson  r = {r_p:.3f}, p = {p_p:.4f}')
print(f'  Spearman r = {r_s:.3f}, p = {p_s:.4f}')

# Tertile analysis
v5_t1, v5_t2 = np.percentile(v5, [33, 67])
for name, mask in [('V5 low', v5 < v5_t1), 
                    ('V5 mid', (v5 >= v5_t1) & (v5 < v5_t2)), 
                    ('V5 high', v5 >= v5_t2)]:
    if mask.sum() >= 5:
        print(f'{name}: n={mask.sum()}, median |Δ-ipTM|={np.median(y[mask]):.4f}')

json.dump({'pearson':[r_p,p_p],'spearman':[r_s,p_s]},
          open(OUT/'v5_continuous_corr.json','w'),indent=2)
