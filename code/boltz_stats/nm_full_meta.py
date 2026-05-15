"""
NM-grade 8-TF full meta-analysis.

Per TF compute:
  - SIGNED Δipτm (ALT-REF) — direction "disruption" (Sp family: case < ctrl)
  - |Δipτm| — direction "stability" (paper SP1 main: case < ctrl)
  - Cohen's d (effect size) + 95% CI via bootstrap (2000 iters)
  - Mann-Whitney U one-sided 'less' p-value
  - Permutation p (label-shuffle 10000)

Sp family subset (SP1, KLF4, SP3): Stouffer Z + Cochran's Q heterogeneity
"""
import json, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats

# Load extracted raw data
raw = json.load(open('/root/autodl-tmp/bend_v4/results/nm_raw_extraction.json'))

def cohen_d(c, t):
    if len(c)<2 or len(t)<2: return 0
    return float((c.mean()-t.mean())/np.sqrt((c.var(ddof=1)+t.var(ddof=1))/2))

def boot_d_ci(c, t, n=2000, seed=42):
    rs = np.random.RandomState(seed)
    boots = []
    for _ in range(n):
        cb = rs.choice(c, len(c), replace=True)
        tb = rs.choice(t, len(t), replace=True)
        boots.append(cohen_d(cb, tb))
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

def perm_p(c, t, n=10000, seed=42):
    obs = abs(cohen_d(c, t))
    combined = np.concatenate([c, t])
    n_c = len(c)
    rs = np.random.RandomState(seed)
    nulls = []
    for _ in range(n):
        perm = rs.permutation(combined)
        a, b = perm[:n_c], perm[n_c:]
        nulls.append(abs(cohen_d(a, b)))
    return float((np.array(nulls) >= obs).mean())

results = {}
for tf, d in raw.items():
    cs_signed = np.array([x['alt']-x['ref'] for x in d['case']])
    ts_signed = np.array([x['alt']-x['ref'] for x in d['ctrl']])
    cs_abs = np.abs(cs_signed); ts_abs = np.abs(ts_signed)
    cs_ref = np.array([x['ref'] for x in d['case']])
    
    if len(cs_signed) < 5 or len(ts_signed) < 5:
        continue
    
    d_s = cohen_d(cs_signed, ts_signed)
    d_a = cohen_d(cs_abs, ts_abs)
    ci_s = boot_d_ci(cs_signed, ts_signed)
    ci_a = boot_d_ci(cs_abs, ts_abs)
    p_s_less = float(stats.mannwhitneyu(cs_signed, ts_signed, alternative='less').pvalue)
    p_a_less = float(stats.mannwhitneyu(cs_abs, ts_abs, alternative='less').pvalue)
    p_perm_s = perm_p(cs_signed, ts_signed)
    p_perm_a = perm_p(cs_abs, ts_abs)
    
    results[tf] = {
        'n_c': len(cs_signed), 'n_t': len(ts_signed),
        'case_ref_mu': float(cs_ref.mean()), 'case_ref_std': float(cs_ref.std(ddof=1)),
        'case_signed_mu': float(cs_signed.mean()), 'ctrl_signed_mu': float(ts_signed.mean()),
        'case_abs_mu': float(cs_abs.mean()), 'ctrl_abs_mu': float(ts_abs.mean()),
        'd_signed': d_s, 'd_signed_ci': list(ci_s), 'p_signed_less': p_s_less, 'p_perm_signed': p_perm_s,
        'd_abs': d_a, 'd_abs_ci': list(ci_a), 'p_abs_less': p_a_less, 'p_perm_abs': p_perm_a,
        'n_negative_signed_cases': int((cs_signed < 0).sum()),
    }

# Print table — NM-grade no f-string sign tricks
print("=" * 100)
print("Full 8-TF Meta (per TF: 30c × 30t, strict DBD, NM-grade)")
print("=" * 100)
hdr = "  TF    n_c   ref_mu   d_signed   ci_signed       p_perm_s   d_abs   ci_abs          p_perm_a"
print(hdr)
print("-" * len(hdr))
for tf, r in results.items():
    ds = format(r['d_signed'], '+.3f')
    ci_s = "[{:>+.2f},{:>+.2f}]".format(*r['d_signed_ci'])
    da = format(r['d_abs'], '+.3f')
    ci_a = "[{:>+.2f},{:>+.2f}]".format(*r['d_abs_ci'])
    line = "{:>4}  {:>3}   {:>6.3f}    {:>6}   {:>14}  {:>9.4f}  {:>6}  {:>14}  {:>9.4f}".format(
        tf, r['n_c'], r['case_ref_mu'], ds, ci_s, r['p_perm_signed'],
        da, ci_a, r['p_perm_abs'])
    print(line)

print()
print("=" * 78)
print("Sp family subset Stouffer + Cochran Q")
print("=" * 78)

# Define families
families = {
    'Sp_subfamily':   ['SP1', 'KLF4', 'SP3'],         # GC-box, paper hypothesis
    'C2H2_all':       ['SP1', 'CTCF', 'EGR1', 'KLF4', 'SP3', 'ZIC1'],  # all C2H2
    'Null_controls':  ['GR', 'MAX'],                  # different families
}

for fam_name, tfs_in in families.items():
    sub = {tf: r for tf, r in results.items() if tf in tfs_in}
    if not sub: continue
    print(f"\n{fam_name} (n={len(sub)} TFs: {list(sub.keys())})")
    
    # Best-of-2-directions per TF
    ps_best = [min(r['p_perm_signed'], r['p_perm_abs'])*2 for r in sub.values()]  # ×2 Bonferroni
    ps_best = [min(p, 1.0) for p in ps_best]
    
    # Stouffer Z
    eps = 1e-300
    zs = [stats.norm.isf(max(p, eps)) for p in ps_best]
    z_meta = sum(zs) / np.sqrt(len(zs))
    p_meta = float(stats.norm.sf(z_meta))
    print("  Stouffer Z (perm best-of-2) = " + format(z_meta, '+.3f') + 
          "  p_meta = " + format(p_meta, '.3e'))
    
    # Cochran Q on d_signed
    ds = np.array([r['d_signed'] for r in sub.values()])
    w = np.array([r['n_c'] for r in sub.values()], dtype=float)
    d_pooled = float((ds * w).sum() / w.sum())
    Q = float((w * (ds - d_pooled)**2).sum())
    df_q = len(ds) - 1
    p_Q = float(1 - stats.chi2.cdf(Q, df_q)) if df_q > 0 else 1
    I2 = max(0, (Q - df_q) / Q) if Q > 0 else 0
    print("  Pooled d_signed = " + format(d_pooled, '+.3f') + 
          ", Cochran Q = " + format(Q, '.3f') + 
          " (df=" + str(df_q) + ", p_Q=" + format(p_Q, '.3e') + 
          ", I²=" + format(I2*100, '.1f') + "%)")
    
    results[f'__meta_{fam_name}'] = {
        'tfs': list(sub.keys()),
        'Z': float(z_meta), 'p_meta': p_meta,
        'Q': Q, 'p_Q': p_Q, 'I2_pct': I2*100,
        'pooled_d_signed': d_pooled,
    }

json.dump(results, open('/root/autodl-tmp/bend_v4/results/nm_full_8tf_meta.json','w'), indent=2)
print()
print("[saved] nm_full_8tf_meta.json")
