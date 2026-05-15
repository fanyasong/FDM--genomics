#!/usr/bin/env python3
"""Non-parametric permutation test as robustness check on regression."""
import json
from pathlib import Path
import numpy as np
from scipy import stats

OUT = Path('/root/autodl-tmp/boltz_rerun')
data = json.load(open(OUT / 'phylop_stratified_data.json'))['enriched_variants']

is_case = np.array([1 if d['group']=='CASE' else 0 for d in data])
y = np.array([d['abs_delta_iptm'] for d in data])
phylop = np.array([d['phylop'] for d in data])

# Observed difference, residualized on phyloP
beta_pp, intercept = np.polyfit(phylop, y, 1)
y_resid = y - (beta_pp * phylop + intercept)
obs_diff = y_resid[is_case==0].mean() - y_resid[is_case==1].mean()
print(f'Observed: control - case (residualized) = {obs_diff:+.4f}')

# Permute group labels
rng = np.random.default_rng(42)
n_perm = 100000
perm_diffs = []
for _ in range(n_perm):
    p = rng.permutation(is_case)
    d = y_resid[p==0].mean() - y_resid[p==1].mean()
    perm_diffs.append(d)
perm_diffs = np.array(perm_diffs)
p_one = float((perm_diffs >= obs_diff).mean())
p_two = float((np.abs(perm_diffs) >= abs(obs_diff)).mean())
print(f'Permutation p (one-sided, control>case): {p_one:.5f}')
print(f'Permutation p (two-sided): {p_two:.5f}')
print(f'Cohen d on residuals: {obs_diff/np.std(y_resid):.3f}')

# Save
json.dump({'observed_diff':obs_diff,'p_one_sided':p_one,'p_two_sided':p_two,
           'n_permutations':n_perm}, open(OUT/'permutation_test.json','w'), indent=2)
