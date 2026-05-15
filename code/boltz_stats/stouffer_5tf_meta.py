"""Stouffer + Cochran Q meta-analysis on confirmed TFs (pre v2 done)."""
import json, numpy as np
from scipy import stats

# Recompute SP1 from paper data
with open('/root/autodl-tmp/mechanism/dipTM_physical_metrics_SP1.json') as f:
    sp1 = json.load(f)
sp1_c = np.array([abs(d['delta_iptm']) for d in sp1 if d['group']=='case'])
sp1_t = np.array([abs(d['delta_iptm']) for d in sp1 if d['group']=='control'])
sp1_d = (sp1_c.mean() - sp1_t.mean()) / np.sqrt((sp1_c.var(ddof=1)+sp1_t.var(ddof=1))/2)
sp1_p = stats.mannwhitneyu(sp1_c, sp1_t, alternative='greater').pvalue

tfs = {
    'SP1':  {'d_abs': float(sp1_d), 'p_one': float(sp1_p),  'family': 'C2H2_Sp'},
    'EGR1': {'d_abs': -0.279,       'p_one': 0.889,         'family': 'C2H2_EGR'},
    'CTCF': {'d_abs': -0.49,        'p_one': 0.03,          'family': 'C2H2_CTCF'},
    'GR':   {'d_abs': 0.054,        'p_one': 0.817,         'family': 'NHR'},
    'MAX':  {'d_abs': -0.255,       'p_one': 0.509,         'family': 'bHLH'},
}

print(f"  {'TF':>6}  {'family':>10}  {'d_abs':>8}  {'p_one':>10}")
for tf, d in tfs.items():
    print(f"  {tf:>6}  {d['family']:>10}  {d['d_abs']:>+8.3f}  {d['p_one']:>10.4f}")

# Stouffer on the C2H2 subset (n=3)
c2h2 = {k:v for k,v in tfs.items() if v['family'].startswith('C2H2')}
zs = [stats.norm.isf(d['p_one']) for d in c2h2.values()]
z_meta = sum(zs) / np.sqrt(len(zs))
p_meta = stats.norm.sf(z_meta)
print(f"\nC2H2 subset (n={len(c2h2)}) Stouffer Z = {z_meta:+.3f}, p_meta = {p_meta:.3e}")
print("After KLF4/SP3/ZIC1 v2: will rerun on n=6 C2H2")

with open('/root/autodl-tmp/mechanism/multi_zf/stouffer_partial.json','w') as f:
    json.dump({'tfs': tfs, 'c2h2_z': float(z_meta), 'c2h2_p_meta': float(p_meta)}, f, indent=2)
