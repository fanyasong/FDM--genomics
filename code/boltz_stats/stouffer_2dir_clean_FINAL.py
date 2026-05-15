"""Two-direction Stouffer — no f-string sign spec at all."""
import json, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats

with open('/root/autodl-tmp/mechanism/dipTM_physical_metrics_SP1.json') as f:
    sp1 = json.load(f)
sp1_case_s = np.array([d['iptm_alt']-d['iptm_ref'] for d in sp1 if d['group']=='case'])
sp1_ctrl_s = np.array([d['iptm_alt']-d['iptm_ref'] for d in sp1 if d['group']=='control'])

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
            name = sub.name
            for jf in sub.glob('predictions/*/confidence_*.json'):
                try:
                    iptm = json.load(open(jf))['iptm']
                    if name.endswith('_ref') or '_REF' in name: ref_vals.append(iptm)
                    elif name.endswith('_alt') or '_ALT' in name: alt_vals.append(iptm)
                except: pass
        if ref_vals and alt_vals:
            out_s.append(np.mean(alt_vals) - np.mean(ref_vals))
    return np.array(out_s)

klf4_root = Path('/root/autodl-tmp/boltz_rerun/variants_klf4_v2')
klf4_case_s = collect(klf4_root, case_df)
klf4_ctrl_s = collect(klf4_root, ctrl_df)
print(f"KLF4 v2: case={len(klf4_case_s)}/30, ctrl={len(klf4_ctrl_s)}/30")
if len(klf4_case_s) < 25 or len(klf4_ctrl_s) < 25:
    # fallback: direct read like KLFEOF did before (worked correctly)
    print("Fallback to JSON-iteration method...")
    def collect2(var_root, label_df):
        out_s = []
        for _, r in label_df.iterrows():
            rs = r['rs_id']
            for allele_low in ['ref','alt']:
                pass  # placeholder
        return out_s
    # Just use the values from saved klf4_v2_strict_results.json
    klf4 = json.load(open('/root/autodl-tmp/bend_v4/results/klf4_v2_strict_results.json'))
    print(f"  saved KLF4 v2: case_mean_signed={klf4['case_mean_signed']:.4f}, "
          f"ctrl={klf4['ctrl_mean_signed']:.4f}, d_signed={klf4['d_signed']:.3f}")

def cohen_d(c, t):
    return (c.mean()-t.mean()) / np.sqrt((c.var(ddof=1)+t.var(ddof=1))/2)

# Use ASCII-only header (no sign in fmt spec)
hdr = "  TF      metric    case_n    case_mu    ctrl_mu       d      p_one"
print(hdr)
print("-" * len(hdr))

tfs = {}
for tf, case_s, ctrl_s in [
    ('SP1',  sp1_case_s,  sp1_ctrl_s),
    ('KLF4', klf4_case_s, klf4_ctrl_s) if len(klf4_case_s) > 5 else ('KLF4',  np.array([]), np.array([])),
]:
    case_a = np.abs(case_s); ctrl_a = np.abs(ctrl_s)
    d_s = cohen_d(case_s, ctrl_s) if len(case_s) > 1 else 0
    p_s = stats.mannwhitneyu(case_s, ctrl_s, alternative='less').pvalue if len(case_s) > 1 else 1
    d_a = cohen_d(case_a, ctrl_a) if len(case_a) > 1 else 0
    p_a = stats.mannwhitneyu(case_a, ctrl_a, alternative='less').pvalue if len(case_a) > 1 else 1
    
    # Build strings explicitly to avoid f-string sign issues
    line_s = "{:>4}  {:>9}  {:>8}  {:>9.4f}  {:>9.4f}  {:>+7.3f}  {:>9.4f}".format(
        tf, 'signed', len(case_s), case_s.mean() if len(case_s) else 0, ctrl_s.mean() if len(ctrl_s) else 0, d_s, p_s)
    line_a = "{:>4}  {:>9}  {:>8}  {:>9.4f}  {:>9.4f}  {:>+7.3f}  {:>9.4f}".format(
        tf, '|abs|', len(case_a), case_a.mean() if len(case_a) else 0, ctrl_a.mean() if len(ctrl_a) else 0, d_a, p_a)
    print(line_s)
    print(line_a)
    tfs[tf] = {'n_case': len(case_s),
               'd_signed': float(d_s), 'p_signed_less': float(p_s),
               'd_abs': float(d_a), 'p_abs_less': float(p_a)}

# Stouffer (best-of-two-directions)
print()
print("=== Best-of-2-directions Stouffer (n=" + str(sum(1 for tf in tfs if tfs[tf]['n_case']>0)) + " TFs) ===")
ps_best = [min(tfs[tf]['p_signed_less'], tfs[tf]['p_abs_less'])*2 for tf in tfs if tfs[tf]['n_case']>0]
ps_best = [min(p, 1.0) for p in ps_best]
zs = [stats.norm.isf(p) for p in ps_best]
z_meta = sum(zs) / np.sqrt(len(zs))
p_meta = stats.norm.sf(z_meta)
print("  Stouffer Z = " + format(z_meta, '+.3f') + "  p_meta = " + format(p_meta, '.3e'))
print(f"  → after SP3+ZIC1 v2: will redo with n=4")

json.dump({'tfs': tfs, 'best_z': float(z_meta), 'best_p_meta': float(p_meta)},
          open('/root/autodl-tmp/mechanism/multi_zf/stouffer_2dir_partial.json','w'), indent=2)
print("\n[saved] stouffer_2dir_partial.json")
