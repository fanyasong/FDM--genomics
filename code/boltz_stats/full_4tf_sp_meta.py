"""Full 4-TF Sp family meta after v2 done."""
import json, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats

case_df = pd.read_csv('/root/autodl-tmp/boltz_rerun/case_variants.tsv', sep='\t')
ctrl_df = pd.read_csv('/root/autodl-tmp/boltz_rerun/control_variants.tsv', sep='\t')

def collect(var_root, label_df):
    out = []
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
            out.append({
                'rs': rs,
                'ref': np.mean(ref_vals), 'alt': np.mean(alt_vals),
                'd_signed': np.mean(alt_vals)-np.mean(ref_vals),
            })
    return out

ROOTS = {
    'SP1':  '/root/autodl-tmp/boltz_rerun/variants',         # paper main, DBD verified correct
    'CTCF': '/root/autodl-tmp/boltz_rerun/variants_ctcf',    # paper rebuttal, partial DBD acceptable
    'EGR1': '/root/autodl-tmp/boltz_rerun/variants_egr1',    # paper, DBD verified correct
    'KLF4': '/root/autodl-tmp/boltz_rerun/variants_klf4_v2', # NEW strict DBD
    'SP3':  '/root/autodl-tmp/boltz_rerun/variants_sp3_v2',  # NEW strict DBD
    'ZIC1': '/root/autodl-tmp/boltz_rerun/variants_zic1_v2', # NEW strict DBD
    # Null controls
    'GR':   '/root/autodl-tmp/boltz_rerun/variants_gr',      # NHR null
    'MAX':  '/root/autodl-tmp/boltz_rerun/variants_max',     # bHLH null
}

results = {}
for tf, root in ROOTS.items():
    rp = Path(root)
    cs = collect(rp, case_df) if rp.exists() else []
    ts = collect(rp, ctrl_df) if rp.exists() else []
    if len(cs) < 5 or len(ts) < 5:
        print("  " + tf + ": SKIP (case=" + str(len(cs)) + ", ctrl=" + str(len(ts)) + ")")
        continue
    cs_signed = np.array([x['d_signed'] for x in cs])
    ts_signed = np.array([x['d_signed'] for x in ts])
    cs_abs = np.abs(cs_signed); ts_abs = np.abs(ts_signed)
    cs_ref = np.array([x['ref'] for x in cs])
    
    d_s = (cs_signed.mean()-ts_signed.mean())/np.sqrt((cs_signed.var(ddof=1)+ts_signed.var(ddof=1))/2)
    d_a = (cs_abs.mean()-ts_abs.mean())/np.sqrt((cs_abs.var(ddof=1)+ts_abs.var(ddof=1))/2)
    p_s = stats.mannwhitneyu(cs_signed, ts_signed, alternative='less').pvalue
    p_a = stats.mannwhitneyu(cs_abs, ts_abs, alternative='less').pvalue
    
    results[tf] = {
        'n_c': len(cs), 'n_t': len(ts),
        'case_ref_mu': float(cs_ref.mean()),
        'case_signed_mu': float(cs_signed.mean()),
        'ctrl_signed_mu': float(ts_signed.mean()),
        'case_abs_mu': float(cs_abs.mean()),
        'ctrl_abs_mu': float(ts_abs.mean()),
        'd_signed': float(d_s), 'p_s_less': float(p_s),
        'd_abs': float(d_a), 'p_a_less': float(p_a),
    }

# Header line — pure string fmt, no + signs
hdr = "  TF    n_c  ref_mu   d_signed   p_s     d_abs    p_a"
print()
print("=" * 70)
print("Full 8-TF Stability vs Disruption Meta")
print("=" * 70)
print(hdr)
print("-" * len(hdr))
for tf, r in results.items():
    ds = format(r['d_signed'], '+.3f')
    da = format(r['d_abs'], '+.3f')
    line = "{:>4}  {:>3}   {:>5.3f}    {:>+6}  {:>6.4f}   {:>+6}  {:>6.4f}".format(
        tf, r['n_c'], r['case_ref_mu'], ds, r['p_s_less'], da, r['p_a_less'])
    print(line)

# Sp family subset (SP1, KLF4, SP3) — predicted homogeneous
sp_fam = {k: v for k, v in results.items() if k in ('SP1','KLF4','SP3')}
print()
print("=" * 70)
print("Sp family subset (SP1, KLF4, SP3) — predicted homogeneous")
print("=" * 70)

# Best-of-2-directions per TF, then Stouffer (Bonferroni × 2 per TF)
print()
print("Best-of-2-directions Stouffer (n=" + str(len(sp_fam)) + " Sp TFs):")
ps = [min(r['p_s_less'], r['p_a_less'])*2 for r in sp_fam.values()]
ps = [min(p, 1.0) for p in ps]
zs = [stats.norm.isf(p) for p in ps]
z_meta = sum(zs) / np.sqrt(len(zs))
p_meta = stats.norm.sf(z_meta)
print("  Z = " + format(z_meta, '+.3f') + "   p_meta = " + format(p_meta, '.3e'))

# Cochran Q for d_signed
ds = np.array([r['d_signed'] for r in sp_fam.values()])
w = np.array([r['n_c'] for r in sp_fam.values()], dtype=float)
d_pooled = (ds * w).sum() / w.sum()
Q = (w * (ds - d_pooled)**2).sum()
df_q = len(ds) - 1
p_Q = 1 - stats.chi2.cdf(Q, df_q)
print("  Cochran Q = " + format(Q, '.3f') + "  df = " + str(df_q) + "  p_Q = " + format(p_Q, '.3e'))
print("  Pooled d_signed = " + format(d_pooled, '+.3f'))
print()
print("Interpretation:")
print("  - small p_meta = Sp family applicability claim supported")
print("  - large p_Q (> 0.05) = Sp TFs are homogeneous (effects consistent)")
print("  - small p_Q (< 0.05) = Sp TFs heterogeneous (different mechanisms — supports dual-axis story)")

# Save
out = {'tfs': results, 'sp_family': {
    'tfs_included': list(sp_fam.keys()),
    'Z_stouffer': float(z_meta), 'p_meta': float(p_meta),
    'Q_cochran': float(Q), 'p_Q': float(p_Q),
    'pooled_d_signed': float(d_pooled),
}}
json.dump(out, open('/root/autodl-tmp/bend_v4/results/full_4tf_sp_meta.json','w'), indent=2)
print()
print("[saved] full_4tf_sp_meta.json")
