#!/usr/bin/env python3
"""Multi-ZF Boltz Result Analyzer — FIXED f-string bug"""
import os, json, sys
import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path

ROOT = Path('/root/autodl-tmp/boltz_rerun')
case_df = pd.read_csv(ROOT / 'case_variants.tsv', sep='\t')
ctrl_df = pd.read_csv(ROOT / 'control_variants.tsv', sep='\t')
print(f"Loaded {len(case_df)} cases, {len(ctrl_df)} controls")
rs_col = 'rs_id' if 'rs_id' in case_df.columns else case_df.columns[0]
print(f"  First case rs: {case_df.iloc[0][rs_col]}")
print(f"  First ctrl rs: {ctrl_df.iloc[0][rs_col]}")

TFS = {
    'SP1':  {'dir': 'variants',       'family': 'C2H2_SP'},
    'CTCF': {'dir': 'variants_ctcf',  'family': 'C2H2_CTCF'},
    'EGR1': {'dir': 'variants_egr1',  'family': 'C2H2_EGR'},
    'GR':   {'dir': 'variants_gr',    'family': 'NHR'},
    'MAX':  {'dir': 'variants_max',   'family': 'bHLH'},
    'KLF4': {'dir': 'variants_klf4',  'family': 'C2H2_SP'},
    'SP3':  {'dir': 'variants_sp3',   'family': 'C2H2_SP'},
    'ZIC1': {'dir': 'variants_zic1',  'family': 'C2H2_ZIC'},
}

def get_iptm(var_dir, rs_id, allele):
    pat = var_dir / f'var_{rs_id}' / f'boltz_results_{rs_id}_{allele}' / 'predictions'
    if not pat.exists(): return []
    vals = []
    for sub in pat.iterdir():
        for jf in sub.glob('confidence_*.json'):
            try: vals.append(json.load(open(jf))['iptm'])
            except: pass
    return vals

def analyze_tf(tf, info):
    var_root = ROOT / info['dir']
    if not var_root.exists(): return None
    case_signed, case_abs, ctrl_signed, ctrl_abs = [], [], [], []
    for df_, sg, abs_ in [(case_df, case_signed, case_abs),
                           (ctrl_df, ctrl_signed, ctrl_abs)]:
        for _, r in df_.iterrows():
            rs = r[rs_col]
            ref = get_iptm(var_root, rs, 'REF')
            alt = get_iptm(var_root, rs, 'ALT')
            if not ref or not alt: continue
            ref_m, alt_m = np.mean(ref), np.mean(alt)
            sg.append(alt_m - ref_m); abs_.append(abs(alt_m - ref_m))
    n_c, n_ct = len(case_signed), len(ctrl_signed)
    if n_c < 5 or n_ct < 5:
        return {'tf': tf, 'family': info['family'], 'status': f'partial: case={n_c} ctrl={n_ct}'}
    cs, cts = np.array(case_signed), np.array(ctrl_signed)
    ca, cta = np.array(case_abs), np.array(ctrl_abs)
    def cd(a, b):
        psd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        return (a.mean() - b.mean()) / (psd + 1e-12)
    d_signed = cd(cs, cts); d_abs = cd(ca, cta)
    p_paper = stats.mannwhitneyu(cs, cts, alternative='less').pvalue
    p_abs_one = stats.mannwhitneyu(ca, cta, alternative='greater').pvalue
    p_two_signed = stats.mannwhitneyu(cs, cts, alternative='two-sided').pvalue
    return {'tf': tf, 'family': info['family'], 'n_case': n_c, 'n_ctrl': n_ct,
            'case_mean_signed': float(cs.mean()), 'ctrl_mean_signed': float(cts.mean()),
            'cohen_d_signed': float(d_signed), 'cohen_d_abs': float(d_abs),
            'p_paper_one_less': float(p_paper), 'p_abs_one_greater': float(p_abs_one),
            'p_two_signed': float(p_two_signed)}

results = []
hdr = f"{'TF':>6}  {'family':>10}  {'n_c':>4}  {'n_ct':>4}  {'d_signed':>9}  {'d_abs':>9}  {'p_paper':>10}  {'p_abs_g':>10}"
sep = "=" * len(hdr)
print(f"\n{sep}\n{hdr}\n{sep}")
for tf, info in TFS.items():
    r = analyze_tf(tf, info)
    if r is None:
        print(f"{tf:>6}  [dir not exists]"); continue
    if 'status' in r:
        print(f"{tf:>6}  {r['family']:>10}  {r['status']}")
        results.append(r); continue
    ds = f"{r['cohen_d_signed']:+.3f}"
    da = f"{r['cohen_d_abs']:+.3f}"
    print(f"{r['tf']:>6}  {r['family']:>10}  {r['n_case']:>4}  {r['n_ctrl']:>4}  "
          f"{ds:>9}  {da:>9}  {r['p_paper_one_less']:>10.2e}  {r['p_abs_one_greater']:>10.2e}")
    results.append(r)

c2h2 = [r for r in results if r.get('family','').startswith('C2H2') and 'p_paper_one_less' in r]
if len(c2h2) >= 2:
    print(f"\n{sep}\nC2H2 ZF Stouffer meta (n={len(c2h2)} TFs, signed less)")
    zs = [stats.norm.isf(r['p_paper_one_less']) for r in c2h2]
    z_comb = sum(zs) / np.sqrt(len(zs))
    p_meta = stats.norm.sf(z_comb)
    print(f"  Z_Stouffer = {z_comb:+.3f}   p_meta = {p_meta:.3e}")
    for r in c2h2:
        print(f"    {r['tf']:>6}: d_signed={r['cohen_d_signed']:+.3f}  p={r['p_paper_one_less']:.3e}")

with open('/root/autodl-tmp/mechanism/multi_zf/zf_meta_analysis.json','w') as f:
    json.dump({'tfs': results, 'c2h2_n': len(c2h2)}, f, indent=2)
print(f"\n[saved] zf_meta_analysis.json")
