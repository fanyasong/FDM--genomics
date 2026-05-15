"""
Two-direction Stouffer meta for SP family-of-applicability.
Direction 1 (stability):    case |Δ| < ctrl |Δ|  (SP1 paper main)
Direction 2 (disruption):   case signed Δ < ctrl signed Δ (raw ALT-REF)

A TF is 'in Sp family' if EITHER direction is significant.
"""
import json, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats

# Compute SP1 from raw iptm_ref/iptm_alt in dipTM JSON
with open('/root/autodl-tmp/mechanism/dipTM_physical_metrics_SP1.json') as f:
    sp1 = json.load(f)
sp1_case_s = np.array([d['iptm_alt']-d['iptm_ref'] for d in sp1 if d['group']=='case'])
sp1_ctrl_s = np.array([d['iptm_alt']-d['iptm_ref'] for d in sp1 if d['group']=='control'])
sp1_case_a = np.abs(sp1_case_s); sp1_ctrl_a = np.abs(sp1_ctrl_s)

# Compute KLF4 v2 from variants_klf4_v2
case_df = pd.read_csv('/root/autodl-tmp/boltz_rerun/case_variants.tsv', sep='\t')
ctrl_df = pd.read_csv('/root/autodl-tmp/boltz_rerun/control_variants.tsv', sep='\t')
def collect(var_root, label_df):
    out_s, out_a = [], []
    for _, r in label_df.iterrows():
        rs = r['rs_id']
        v_dir = var_root / f'var_{rs}'
        if not v_dir.exists(): continue
        ref_vals, alt_vals = [], []
        for sub in v_dir.iterdir():
            for jf in sub.glob('predictions/*/confidence_*.json'):
                try:
                    iptm = json.load(open(jf))['iptm']
                    if '_ref' in str(jf.parent.parent.parent): ref_vals.append(iptm)
                    elif '_alt' in str(jf.parent.parent.parent): alt_vals.append(iptm)
                except: pass
        if ref_vals and alt_vals:
            d = np.mean(alt_vals) - np.mean(ref_vals)
            out_s.append(d); out_a.append(abs(d))
    return np.array(out_s), np.array(out_a)

klf4_root = Path('/root/autodl-tmp/boltz_rerun/variants_klf4_v2')
klf4_case_s, klf4_case_a = collect(klf4_root, case_df)
klf4_ctrl_s, klf4_ctrl_a = collect(klf4_root, ctrl_df)

def cohen_d(c, t):
    return (c.mean()-t.mean()) / np.sqrt((c.var(ddof=1)+t.var(ddof=1))/2)

print(f"{'TF':>6}  {'metric':>8}  {'case_n':>7}  {'case_mu':>9}  {'ctrl_mu':>9}  {'d':>+7}  {'p_one':>9}")
print("-"*80)
tfs = {}
for tf, case_s, ctrl_s, case_a, ctrl_a in [
    ('SP1',  sp1_case_s,  sp1_ctrl_s,  sp1_case_a,  sp1_ctrl_a),
    ('KLF4', klf4_case_s, klf4_ctrl_s, klf4_case_a, klf4_ctrl_a),
]:
    # signed (test: case < ctrl, disruption)
    d_s = cohen_d(case_s, ctrl_s)
    p_s = stats.mannwhitneyu(case_s, ctrl_s, alternative='less').pvalue
    # abs (test: case < ctrl, stability)
    d_a = cohen_d(case_a, ctrl_a)
    p_a = stats.mannwhitneyu(case_a, ctrl_a, alternative='less').pvalue
    ds = f"{d_s:+.3f}"; da = f"{d_a:+.3f}"
    print(f"{tf:>6}  {'signed':>8}  {len(case_s):>7}  {case_s.mean():>9.4f}  {ctrl_s.mean():>9.4f}  {ds:>7}  {p_s:>9.4f}")
    print(f"{tf:>6}  {'|abs|':>8}  {len(case_a):>7}  {case_a.mean():>9.4f}  {ctrl_a.mean():>9.4f}  {da:>7}  {p_a:>9.4f}")
    tfs[tf] = {'d_signed': float(d_s), 'p_signed_less': float(p_s),
               'd_abs': float(d_a), 'p_abs_less': float(p_a)}

# Take BEST of two directions per TF (min p), then Stouffer
print(f"\n=== Best-direction Stouffer (n=2 Sp TFs) ===")
ps_best = [min(tfs[tf]['p_signed_less'], tfs[tf]['p_abs_less']) for tf in tfs]
# Bonferroni penalty for 2 tests per TF
ps_corrected = [min(p*2, 1.0) for p in ps_best]
print(f"  best p_one (×2 Bonferroni) per TF: SP1={ps_corrected[0]:.4f}, KLF4={ps_corrected[1]:.4f}")
zs = [stats.norm.isf(p) for p in ps_corrected]
z_meta = sum(zs) / np.sqrt(len(zs))
p_meta = stats.norm.sf(z_meta)
print(f"  Stouffer Z = {z_meta:+.3f}  p_meta = {p_meta:.3e}")
print(f"  After SP3+ZIC1 v2: will rerun on n=4")

with open('/root/autodl-tmp/mechanism/multi_zf/stouffer_2dir_partial.json','w') as f:
    json.dump({'tfs': tfs, 'best_z': float(z_meta), 'best_p_meta': float(p_meta)}, f, indent=2)
print(f"\n[saved] stouffer_2dir_partial.json")
