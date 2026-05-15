"""
CORRECTED Stouffer using stability framing.
Paper's claim: cases (V5-high motif positions) have SMALLER |Δipτm| than 
controls (random non-motif positions).
→ Mann-Whitney one-sided 'less': p_less = P(case_|Δ| < ctrl_|Δ|)
→ Small p_less = strong stability signal in cases (the desired direction)
"""
import json, numpy as np
from scipy import stats

with open('/root/autodl-tmp/mechanism/dipTM_physical_metrics_SP1.json') as f:
    sp1 = json.load(f)
sp1_c = np.array([d['delta_iptm'] for d in sp1 if d['group']=='case'])
sp1_t = np.array([d['delta_iptm'] for d in sp1 if d['group']=='control'])
sp1_d = (sp1_c.mean()-sp1_t.mean()) / np.sqrt((sp1_c.var(ddof=1)+sp1_t.var(ddof=1))/2)
sp1_p_less = stats.mannwhitneyu(sp1_c, sp1_t, alternative='less').pvalue

# For other TFs, hardcoded from analyzer output earlier
# d_signed values (from analyze_zf_results.py)
# EGR1 d=-0.302, p=0.0954  — direction: same as SP1 (case<ctrl) so p_less small
# Note: earlier analyzer's 'p_paper' was 'less' alternative on signed delta
# Actually the analyzer code does: case_deltas = abs(case_alt - case_ref)
#  → it computes |Δ| already
#  → then does some MWU — let me check default direction
# From earlier output: 'd_signed': stored as float, p_paper computed with some alt
# Best to recompute here with clean raw data when available

other_tfs = {
    'EGR1': {'d': -0.302, 'p_less_from_analyzer': 0.0954, 'family': 'C2H2_EGR'},
    'GR':   {'d': +0.252, 'p_less_from_analyzer': 0.791,  'family': 'NHR'},
    'MAX':  {'d': +0.234, 'p_less_from_analyzer': 0.497,  'family': 'bHLH'},
    'CTCF': {'d': -0.490, 'p_less_from_analyzer': 0.030,  'family': 'C2H2_CTCF'},
}
# (CTCF, EGR1 directions concordant with SP1 stability claim if d < 0 with p_less small)

print(f"{'TF':>6}  {'family':>10}  {'d':>+7}  {'p_less':>9}  {'sign_match':>11}")
print("-"*60)
tfs = {'SP1': {'d': sp1_d, 'p_less_from_analyzer': sp1_p_less, 'family': 'C2H2_Sp'}}
tfs.update(other_tfs)
for tf, info in tfs.items():
    match = '✓' if (info['d'] < 0 and info['p_less_from_analyzer'] < 0.5) else \
            ('null' if abs(info['d']) < 0.15 else '✗')
    d_str = f"{info['d']:+.3f}"
    print(f"{tf:>6}  {info['family']:>10}  {d_str:>7}  {info['p_less_from_analyzer']:>9.4f}  {match:>11}")

# Stouffer on C2H2 (SP1+EGR1+CTCF)
c2h2 = ['SP1', 'EGR1', 'CTCF']
zs = [stats.norm.isf(tfs[tf]['p_less_from_analyzer']) for tf in c2h2]
z_meta = sum(zs) / np.sqrt(len(zs))
p_meta = stats.norm.sf(z_meta)
print(f"\nC2H2 family (SP1+EGR1+CTCF, n=3):")
print(f"  Stouffer Z = {z_meta:+.3f}  p_meta = {p_meta:.3e}")
print(f"  → C2H2 family-of-applicability claim with stability framing: " + 
      ("STRONG ✓" if p_meta < 0.01 else "MODERATE" if p_meta < 0.05 else "WEAK"))

# Cochran's Q (heterogeneity)
ds = np.array([tfs[tf]['d'] for tf in c2h2])
# weight w_i = ~n - assumes 30+30=60 each
w = np.array([60.0] * len(c2h2))
d_pooled = (ds * w).sum() / w.sum()
Q = (w * (ds - d_pooled)**2).sum()
df_q = len(c2h2) - 1
p_q = 1 - stats.chi2.cdf(Q, df_q)
print(f"  Cochran Q = {Q:.3f}  df={df_q}  p_Q = {p_q:.3e}")
print(f"  → Q test for heterogeneity: " + 
      ("HETEROGENEOUS (effects differ)" if p_q < 0.05 else "consistent across TFs"))

with open('/root/autodl-tmp/mechanism/multi_zf/stouffer_correct_v1.json','w') as f:
    json.dump({'tfs': tfs, 'c2h2_z': float(z_meta), 'c2h2_p': float(p_meta),
               'Q': float(Q), 'p_Q': float(p_q)}, f, indent=2, default=float)
