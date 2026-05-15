#!/usr/bin/env python3
"""Multi-variate regression: |Δ-ipTM| ~ V5_group + phyloP + GC + AF."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import t as t_dist

OUT = Path('/root/autodl-tmp/boltz_rerun')
data = json.load(open(OUT / 'phylop_stratified_data.json'))['enriched_variants']

# Add GC + AF from original TSV
import csv
gc_af = {}
for tsv in ['case_variants.tsv', 'control_variants.tsv']:
    with open(OUT / tsv) as f:
        reader = csv.DictReader(f, delimiter='\t')
        for row in reader:
            gc_af[row['rs_id']] = (float(row['gc']), float(row['af_max']))

is_case = []; phylop = []; gc = []; af = []; y = []
for d in data:
    if d['rs_id'] not in gc_af: continue
    is_case.append(1 if d['group']=='CASE' else 0)
    phylop.append(d['phylop'])
    g, a = gc_af[d['rs_id']]
    gc.append(g); af.append(a)
    y.append(d['abs_delta_iptm'])

is_case = np.array(is_case); phylop = np.array(phylop)
gc = np.array(gc); af = np.array(af); y = np.array(y)

print(f'n = {len(y)}')
X = np.column_stack([np.ones(len(y)), is_case, phylop, gc, af])
beta, *_ = np.linalg.lstsq(X, y, rcond=None)
yhat = X @ beta
sigma2 = np.sum((y-yhat)**2)/(len(y)-X.shape[1])
cov = sigma2 * np.linalg.inv(X.T @ X)
se = np.sqrt(np.diag(cov))
t_stats = beta / se
p_vals = 2 * (1 - t_dist.cdf(np.abs(t_stats), df=len(y)-X.shape[1]))

print(f'\nFull model: |Δ-ipTM| ~ V5_group + phyloP + GC + AF')
print(f'{"Variable":<12} {"β":>10} {"SE":>10} {"p":>10}')
print('-' * 50)
for name, b, s, p in zip(['intercept','is_case','phyloP','GC','AF'], beta, se, p_vals):
    sig = '***' if p<0.001 else ('**' if p<0.01 else ('*' if p<0.05 else 'n.s.'))
    print(f'{name:<12} {b:>10.4f} {s:>10.4f} {p:>10.4f} {sig}')

# Save
json.dump({'beta':beta.tolist(),'se':se.tolist(),'p_values':p_vals.tolist(),
           'variable_names':['intercept','is_case','phyloP','GC','AF'],
           'n':len(y),'r_squared':float(1 - np.sum((y-yhat)**2)/np.sum((y-y.mean())**2))},
          open(OUT/'full_regression.json','w'), indent=2)
