#!/usr/bin/env python3
"""SP1 + CTCF combined analysis: meta-analysis + per-TF + cross-TF correlation."""
import json
from pathlib import Path
import numpy as np
from scipy import stats
from scipy.stats import t as t_dist
import csv
import pyBigWig

OUT = Path('/root/autodl-tmp/boltz_rerun')
PHYLOP = '/root/autodl-fs/phyloP.bw'

def load_results(dirname):
    out = []
    for p in (OUT/dirname).glob('*/result.json'):
        try:
            r = json.load(open(p))
            if r.get('abs_delta_iptm') is not None:
                out.append(r)
        except: pass
    return out

sp1 = load_results('variants')
ctcf = load_results('variants_ctcf')
print(f'SP1:  case={sum(1 for r in sp1 if r["group"]=="CASE")}, ctrl={sum(1 for r in sp1 if r["group"]=="CONTROL")}')
print(f'CTCF: case={sum(1 for r in ctcf if r["group"]=="CASE")}, ctrl={sum(1 for r in ctcf if r["group"]=="CONTROL")}')

# Load phyloP + GC + AF
bw = pyBigWig.open(PHYLOP)
phylop_arr = np.nan_to_num(np.array(bw.values('chr10', 0, bw.chroms()['chr10']), dtype=np.float32))
bw.close()
gc_af = {}
for tsv in ['case_variants.tsv', 'control_variants.tsv']:
    with open(OUT/tsv) as f:
        for row in csv.DictReader(f, delimiter='\t'):
            gc_af[row['rs_id']] = (float(row['gc']), float(row['af_max']))

def enrich(results):
    out = []
    for r in results:
        if r['rs_id'] not in gc_af: continue
        pos = r['pos'] - 1
        if not (0 <= pos < len(phylop_arr)): continue
        g, a = gc_af[r['rs_id']]
        out.append({**r, 'phylop': float(phylop_arr[pos]), 'gc': g, 'af': a})
    return out

sp1e = enrich(sp1); ctcfe = enrich(ctcf)

print('\n' + '='*70)
print('SP1 RESULTS')
print('='*70)
case_y = [r['abs_delta_iptm'] for r in sp1e if r['group']=='CASE']
ctrl_y = [r['abs_delta_iptm'] for r in sp1e if r['group']=='CONTROL']
u, p = stats.mannwhitneyu(case_y, ctrl_y, alternative='less')
cd = (np.mean(case_y)-np.mean(ctrl_y))/np.sqrt(0.5*(np.var(case_y)+np.var(ctrl_y)))
print(f'Mann-Whitney p = {p:.4g}, Cohen d = {cd:.3f}')
print(f'median: case={np.median(case_y):.4f}, ctrl={np.median(ctrl_y):.4f}')

print('\n' + '='*70)
print('CTCF RESULTS')
print('='*70)
case_y = [r['abs_delta_iptm'] for r in ctcfe if r['group']=='CASE']
ctrl_y = [r['abs_delta_iptm'] for r in ctcfe if r['group']=='CONTROL']
u, p = stats.mannwhitneyu(case_y, ctrl_y, alternative='less')
cd = (np.mean(case_y)-np.mean(ctrl_y))/np.sqrt(0.5*(np.var(case_y)+np.var(ctrl_y)))
print(f'Mann-Whitney p = {p:.4g}, Cohen d = {cd:.3f}')
print(f'median: case={np.median(case_y):.4f}, ctrl={np.median(ctrl_y):.4f}')

# CTCF phyloP-controlled
print('\n=== CTCF: phyloP-controlled regression ===')
is_case = np.array([1 if r['group']=='CASE' else 0 for r in ctcfe])
y = np.array([r['abs_delta_iptm'] for r in ctcfe])
phylop = np.array([r['phylop'] for r in ctcfe])
gc = np.array([r['gc'] for r in ctcfe])
af = np.array([r['af'] for r in ctcfe])
X = np.column_stack([np.ones(len(y)), is_case, phylop, gc, af])
beta, *_ = np.linalg.lstsq(X, y, rcond=None)
yhat = X @ beta
sigma2 = np.sum((y-yhat)**2)/(len(y)-X.shape[1])
cov = sigma2 * np.linalg.inv(X.T @ X)
se = np.sqrt(np.diag(cov))
p_vals = 2*(1-t_dist.cdf(np.abs(beta/se), df=len(y)-X.shape[1]))
for n, b, p in zip(['intercept','is_case','phyloP','GC','AF'], beta, p_vals):
    sig = '***' if p<0.001 else ('**' if p<0.01 else ('*' if p<0.05 else 'n.s.'))
    print(f'  {n:<10} β={b:+.4f}  p={p:.4f}  {sig}')

# === COMBINED META-ANALYSIS ===
print('\n' + '='*70)
print('COMBINED SP1 + CTCF (n=120)')
print('='*70)
combined_case = ([r['abs_delta_iptm'] for r in sp1e if r['group']=='CASE'] + 
                 [r['abs_delta_iptm'] for r in ctcfe if r['group']=='CASE'])
combined_ctrl = ([r['abs_delta_iptm'] for r in sp1e if r['group']=='CONTROL'] + 
                 [r['abs_delta_iptm'] for r in ctcfe if r['group']=='CONTROL'])
u, p = stats.mannwhitneyu(combined_case, combined_ctrl, alternative='less')
cd = (np.mean(combined_case)-np.mean(combined_ctrl))/np.sqrt(0.5*(np.var(combined_case)+np.var(combined_ctrl)))
print(f'Combined Mann-Whitney p = {p:.4g}, Cohen d = {cd:.3f}')
print(f'  case (n={len(combined_case)}): median={np.median(combined_case):.4f}, mean={np.mean(combined_case):.4f}')
print(f'  ctrl (n={len(combined_ctrl)}): median={np.median(combined_ctrl):.4f}, mean={np.mean(combined_ctrl):.4f}')

# Stouffer's combined p (proper meta-analysis)
sp1_p = stats.mannwhitneyu([r['abs_delta_iptm'] for r in sp1e if r['group']=='CASE'],
                            [r['abs_delta_iptm'] for r in sp1e if r['group']=='CONTROL'],
                            alternative='less').pvalue
ctcf_p = stats.mannwhitneyu([r['abs_delta_iptm'] for r in ctcfe if r['group']=='CASE'],
                             [r['abs_delta_iptm'] for r in ctcfe if r['group']=='CONTROL'],
                             alternative='less').pvalue
# Stouffer's Z
from scipy.stats import norm
z_sp1 = norm.ppf(1 - sp1_p)
z_ctcf = norm.ppf(1 - ctcf_p)
z_combined = (z_sp1 + z_ctcf) / np.sqrt(2)
p_stouffer = 1 - norm.cdf(z_combined)
print(f"\nStouffer's combined p (SP1 + CTCF): {p_stouffer:.4g}")
print(f"  SP1 p = {sp1_p:.4g} (Z={z_sp1:.3f})")
print(f"  CTCF p = {ctcf_p:.4g} (Z={z_ctcf:.3f})")

# Fisher's combined p
chi2 = -2 * (np.log(sp1_p) + np.log(ctcf_p))
p_fisher = 1 - stats.chi2.cdf(chi2, df=4)
print(f"Fisher's combined p (SP1 + CTCF): {p_fisher:.4g}")

# === Cross-TF correlation: 同一变异在 SP1 vs CTCF 是否相关 ===
print('\n=== Cross-TF correlation (same variant, different TFs) ===')
sp1_d = {r['rs_id']: r['abs_delta_iptm'] for r in sp1}
ctcf_d = {r['rs_id']: r['abs_delta_iptm'] for r in ctcf}
common = set(sp1_d) & set(ctcf_d)
sp1_v = [sp1_d[k] for k in common]
ctcf_v = [ctcf_d[k] for k in common]
if len(common) >= 20:
    r_p, p_p = stats.pearsonr(sp1_v, ctcf_v)
    r_s, p_s = stats.spearmanr(sp1_v, ctcf_v)
    print(f'n={len(common)}, Pearson r={r_p:.3f} (p={p_p:.4f})')
    print(f'           Spearman r={r_s:.3f} (p={p_s:.4f})')
    print('Interpretation:')
    print('  HIGH correlation → effect is variant-specific (general structural sensitivity)')
    print('  LOW  correlation → effect is TF-specific (context-dependent)')

# Save all
out = {
    'sp1': {'n_case':len([r for r in sp1e if r['group']=='CASE']),
            'p_one_sided':float(sp1_p),'cohen_d':float(cd)},
    'ctcf': {'n_case':len([r for r in ctcfe if r['group']=='CASE']),
             'p_one_sided':float(ctcf_p)},
    'combined_pooled_p': float(p),
    'stouffer_p': float(p_stouffer),
    'fisher_p': float(p_fisher),
    'cross_tf_pearson': float(r_p) if len(common)>=20 else None,
    'cross_tf_spearman': float(r_s) if len(common)>=20 else None,
}
json.dump(out, open(OUT/'sp1_ctcf_combined.json','w'), indent=2)
print(f'\nWrote sp1_ctcf_combined.json')
