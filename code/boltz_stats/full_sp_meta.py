"""Full Sp family meta on all 4 TFs after v2 done. Run after all_zfs_v2_done.txt exists."""
import json, numpy as np, pandas as pd, os
from pathlib import Path
from scipy import stats

case_df = pd.read_csv('/root/autodl-tmp/boltz_rerun/case_variants.tsv', sep='\t')
ctrl_df = pd.read_csv('/root/autodl-tmp/boltz_rerun/control_variants.tsv', sep='\t')

def collect(var_root, label_df):
    out_s = []
    for _, r in label_df.iterrows():
        rs = r['rs_id']
        v_dir = var_root / f'var_{rs}'
        if not v_dir.exists(): continue
        ref_vals, alt_vals = [], []
        for sub in v_dir.iterdir():
            if not sub.is_dir(): continue
            for jf in sub.glob('predictions/*/confidence_*.json'):
                try:
                    iptm = json.load(open(jf))['iptm']
                    if sub.name.endswith('_ref'): ref_vals.append(iptm)
                    elif sub.name.endswith('_alt'): alt_vals.append(iptm)
                except: pass
        if ref_vals and alt_vals:
            out_s.append(np.mean(alt_vals) - np.mean(ref_vals))
    return np.array(out_s)

# All Sp/KLF family TFs (with strict DBD)
ROOTS = {
    'SP1':  '/root/autodl-tmp/boltz_rerun/variants',
    'KLF4': '/root/autodl-tmp/boltz_rerun/variants_klf4_v2',
    'SP3':  '/root/autodl-tmp/boltz_rerun/variants_sp3_v2',
    # EGR1 = C2H2 but different sub-family, include for control 
    'EGR1': '/root/autodl-tmp/boltz_rerun/variants_egr1',
}

results = {}
for tf, root in ROOTS.items():
    rp = Path(root)
    if not rp.exists(): 
        print(f"{tf}: {root} does not exist"); continue
    cs = collect(rp, case_df); ts = collect(rp, ctrl_df)
    if len(cs) < 5 or len(ts) < 5:
        print(f"{tf}: partial cs={len(cs)}, ts={len(ts)}"); continue
    ca = np.abs(cs); ta = np.abs(ts)
    d_s = (cs.mean()-ts.mean())/np.sqrt((cs.var(ddof=1)+ts.var(ddof=1))/2)
    d_a = (ca.mean()-ta.mean())/np.sqrt((ca.var(ddof=1)+ta.var(ddof=1))/2)
    p_s = stats.mannwhitneyu(cs, ts, alternative='less').pvalue
    p_a = stats.mannwhitneyu(ca, ta, alternative='less').pvalue
    results[tf] = {'n_c': len(cs), 'n_t': len(ts),
                   'case_ref_mu': float(cs.mean()), 'ctrl_ref_mu': float(ts.mean()),
                   'd_signed': float(d_s), 'p_signed_less': float(p_s),
                   'd_abs': float(d_a), 'p_abs_less': float(p_a)}

# Print table (no f-string sign issues)
print()
print("="*80)
print("Sp family Full Stouffer Meta (all TFs strict DBD)")
print("="*80)
hdr = "  TF    n_c  n_t   d_signed  p_s_less   d_abs   p_a_less"
print(hdr)
print("-" * len(hdr))
for tf, r in results.items():
    line = "{:>4}  {:>3}  {:>3}   {:>+8.3f}  {:>9.4f}   {:>+5.3f}  {:>9.4f}".format(
        tf, r['n_c'], r['n_t'], r['d_signed'], r['p_signed_less'],
        r['d_abs'], r['p_abs_less'])
    print(line)

# Stouffer + Cochran Q
print()
ps_best = [min(r['p_signed_less'], r['p_abs_less'])*2 for r in results.values()]
ps_best = [min(p, 1.0) for p in ps_best]
zs = [stats.norm.isf(p) for p in ps_best]
z_meta = sum(zs) / np.sqrt(len(zs))
p_meta = stats.norm.sf(z_meta)
print("Best-of-2 Stouffer (n=" + str(len(ps_best)) + "):  Z = " + format(z_meta, '+.3f') + 
      "  p_meta = " + format(p_meta, '.3e'))

# Cochran Q (heterogeneity on d_signed)
ds = np.array([r['d_signed'] for r in results.values()])
w = np.array([float(r['n_c']) for r in results.values()])
d_pooled = (ds * w).sum() / w.sum()
Q = (w * (ds - d_pooled)**2).sum()
df_q = len(ds) - 1
p_q = 1 - stats.chi2.cdf(Q, df_q) if df_q > 0 else 1
print("Cochran Q (heterogeneity in d_signed): Q = " + format(Q, '.3f') +
      "  df = " + str(df_q) + "  p_Q = " + format(p_q, '.3e'))
print("Pooled d_signed = " + format(d_pooled, '+.3f'))

json.dump({'tfs': results, 'meta_z': float(z_meta), 'p_meta': float(p_meta),
           'Q': float(Q), 'p_Q': float(p_q), 'pooled_d': float(d_pooled)},
          open('/root/autodl-tmp/bend_v4/results/full_sp_meta.json','w'), indent=2)
print("[saved] full_sp_meta.json")
