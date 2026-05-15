#!/usr/bin/env python3
"""Full CTCF analysis: same statistical pipeline as SP1."""
import json
from pathlib import Path
import numpy as np
from scipy import stats
from scipy.stats import t as t_dist

OUT = Path('/root/autodl-tmp/boltz_rerun')
import pyBigWig

# Load CTCF results
results = []
for p in (OUT / 'variants_ctcf').glob('*/result.json'):
    try: results.append(json.load(open(p)))
    except: pass

# Load phyloP, GC, AF
bw = pyBigWig.open('/root/autodl-fs/phyloP.bw')
phylop_arr = np.nan_to_num(np.array(bw.values('chr10', 0, bw.chroms()['chr10']), dtype=np.float32))
bw.close()

import csv
gc_af = {}
for tsv in ['case_variants.tsv', 'control_variants.tsv']:
    with open(OUT / tsv) as f:
        for row in csv.DictReader(f, delimiter='\t'):
            gc_af[row['rs_id']] = (float(row['gc']), float(row['af_max']))

valid = []
for r in results:
    if r.get('abs_delta_iptm') is None: continue
    if r['rs_id'] not in gc_af: continue
    pos = r['pos'] - 1
    if not (0 <= pos < len(phylop_arr)): continue
    g, a = gc_af[r['rs_id']]
    valid.append({'group': r['group'], 'y': r['abs_delta_iptm'],
                  'phylop': float(phylop_arr[pos]), 'gc': g, 'af': a, 'v5': r['v5_score']})

case_y = [v['y'] for v in valid if v['group']=='CASE']
ctrl_y = [v['y'] for v in valid if v['group']=='CONTROL']
print(f'CTCF n: case={len(case_y)}, ctrl={len(ctrl_y)}')

if len(case_y) >= 10 and len(ctrl_y) >= 10:
    u, p = stats.mannwhitneyu(case_y, ctrl_y, alternative='less')
    pooled = np.sqrt(0.5*(np.var(case_y)+np.var(ctrl_y)))
    cd = (np.mean(case_y) - np.mean(ctrl_y)) / max(pooled,1e-9)
    print(f'\nMann-Whitney (case<ctrl): p = {p:.4f}, Cohen d = {cd:.3f}')
    print(f'median case = {np.median(case_y):.4f}, ctrl = {np.median(ctrl_y):.4f}')

# Multivariate
is_case = np.array([1 if v['group']=='CASE' else 0 for v in valid])
y = np.array([v['y'] for v in valid])
phylop = np.array([v['phylop'] for v in valid])
gc = np.array([v['gc'] for v in valid])
af = np.array([v['af'] for v in valid])

X = np.column_stack([np.ones(len(y)), is_case, phylop, gc, af])
beta, *_ = np.linalg.lstsq(X, y, rcond=None)
yhat = X @ beta
sigma2 = np.sum((y-yhat)**2)/(len(y)-X.shape[1])
cov = sigma2 * np.linalg.inv(X.T @ X)
se = np.sqrt(np.diag(cov))
p_vals = 2*(1-t_dist.cdf(np.abs(beta/se), df=len(y)-X.shape[1]))
print(f'\nCTCF Multivariate: |Δ-ipTM| ~ V5 + phyloP + GC + AF')
for n, b, p in zip(['intcpt','is_case','phyloP','GC','AF'], beta, p_vals):
    s = '***' if p<0.001 else ('**' if p<0.01 else ('*' if p<0.05 else 'n.s.'))
    print(f'  {n:<10} β={b:+.4f}  p={p:.4f}  {s}')

# Cross-TF correlation: SP1 vs CTCF Δ-ipTM
print('\n=== SP1 vs CTCF Δ-ipTM correlation (same variants, different TFs) ===')
sp1 = {r['rs_id']: r['abs_delta_iptm'] for r in 
       [json.load(open(p)) for p in (OUT/'variants').glob('*/result.json')]
       if r.get('abs_delta_iptm') is not None}
ctcf = {r['rs_id']: r['abs_delta_iptm'] for r in results if r.get('abs_delta_iptm') is not None}
common = set(sp1) & set(ctcf)
sp1_v = [sp1[k] for k in common]; ctcf_v = [ctcf[k] for k in common]
if len(common) >= 20:
    r_p, p_p = stats.pearsonr(sp1_v, ctcf_v)
    print(f'n={len(common)}, Pearson r={r_p:.3f}, p={p_p:.4f}')
    print('  (high correlation = effect is variant-specific not TF-specific)')

json.dump({'n_total':len(valid),'beta':beta.tolist(),'p_vals':p_vals.tolist()},
          open(OUT/'ctcf_full_results.json','w'),indent=2)
