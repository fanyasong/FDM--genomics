"""
Bimodal distance on V5-Large hidden_norm per position.
PAPER CLAIM (v3.11 88M chr10 atlas, prior Claude transcripts):
  FDM    : bimodal distance 0.84-0.90 (sharp)
  NT-500M: ~0.44
  Hyena  : ~0.19

Here we measure V5-Large 30M (we don't have v3.11 atlas yet).
Compare across chr22 / chr10 / chr1. Also examine per-layer differences.

Method: 'bimodal distance' = (mode_high - mode_low) / pooled_sigma
        Compute via Gaussian mixture or simple percentile method.
"""
import numpy as np, json, os
from scipy import stats

ATLASES = {
    'chr22': '/root/autodl-tmp/exp3_zenodo/atlases/V5_LARGE_12L_ALL_SIGNALS_chr22_layers0_3_6_11.npz',
    'chr10': '/root/autodl-tmp/exp3_zenodo/atlases/V5_LARGE_12L_ALL_SIGNALS_chr10_layers0_3_6_11.npz',
    'chr1':  '/root/autodl-tmp/exp3_zenodo/atlases/V5_LARGE_12L_ALL_SIGNALS_chr1_layers0_3_6_11.npz',
}

def hartigan_dip_proxy(x, n_sub=100000):
    """Quick proxy for bimodality: cohen-style mode separation."""
    if len(x) > n_sub:
        x = np.random.RandomState(42).choice(x, n_sub, replace=False)
    # Remove top/bottom 1% outliers
    x = x[(x > np.percentile(x,1)) & (x < np.percentile(x,99))]
    # Top-10% mode mean - bottom-10% mode mean, scaled by std
    hi = x[x >= np.percentile(x, 90)].mean()
    lo = x[x <= np.percentile(x, 10)].mean()
    return (hi - lo) / x.std()

print(f"{'chrom':6}  {'layer':>5}  {'n_pos':>10}  {'hn_mean':>9}  {'hn_std':>9}  {'bimodal_d':>10}  {'top10':>8}  {'bot10':>8}")
print("="*92)
out = {}
for chrom, path in ATLASES.items():
    if not os.path.exists(path):
        print(f"{chrom}: MISSING {path}"); continue
    a = np.load(path)
    signal = a['signal']
    layers = list(a['target_layers'])
    names = list(a['signal_names'])
    # hidden_norm is channel 0 per names; verify
    hn_idx = names.index('hidden_norm') if 'hidden_norm' in names else 0
    chr_out = {}
    for li, L in enumerate(layers):
        hn = signal[hn_idx, li].astype(np.float32)
        # filter finite, non-zero
        hn = hn[np.isfinite(hn) & (hn > 0)]
        if len(hn) == 0: continue
        d = hartigan_dip_proxy(hn)
        hi = np.percentile(hn, 95)
        lo = np.percentile(hn, 5)
        chr_out[f'L{L}'] = {
            'n': int(len(hn)),
            'mean': float(hn.mean()),
            'std': float(hn.std()),
            'bimodal_d': float(d),
            'top10_mean': float(hn[hn>=np.percentile(hn,90)].mean()),
            'bot10_mean': float(hn[hn<=np.percentile(hn,10)].mean()),
        }
        print(f"{chrom:6}  L{L:>3}  {len(hn):>10}  "
              f"{hn.mean():>9.3f}  {hn.std():>9.3f}  {d:>10.3f}  "
              f"{chr_out[f'L{L}']['top10_mean']:>8.3f}  {chr_out[f'L{L}']['bot10_mean']:>8.3f}")
    out[chrom] = chr_out

with open('/root/autodl-tmp/bend_v4/results/bimodal_v5_atlas.json', 'w') as f:
    json.dump(out, f, indent=2)
print(f"\n[saved] bimodal_v5_atlas.json")
print()
print("INTERPRETATION:")
print(f"  - Layer-wise bimodal distance: highest layer (L11) should be SHARPEST per paper")
print(f"  - Cross-chr robust: if chr1 (holdout) shows same pattern, → architecture-defined")
print(f"  - V5-Large vs v3.11 comparison needs v3.11 atlas (still queued)")
