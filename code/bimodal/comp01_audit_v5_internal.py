"""
V5-Large self-replication: Comp 0 positions identified by L11 hidden_norm
on chr1 vs chr10 — do they fall on homologous loci (paralogs, conservation)?
This is a SANITY check, not the V5-vs-v3.11 cross-model comparison
(which needs v3.11 atlas).

But we CAN compute: how SHARP is the bimodal cluster boundary at L11?
And what's the fraction of positions in Comp 0 vs Comp 1?

Paper claim: Comp 1 ~1825 segments (~2% of positions),
             Comp 0 ~9700 segments (~10% of positions),
             rest = Comp -1 (low-hn baseline).
"""
import numpy as np, json
from scipy import stats

ATLASES = {
    'chr1':  '/root/autodl-tmp/exp3_zenodo/atlases/V5_LARGE_12L_ALL_SIGNALS_chr1_layers0_3_6_11.npz',
    'chr10': '/root/autodl-tmp/exp3_zenodo/atlases/V5_LARGE_12L_ALL_SIGNALS_chr10_layers0_3_6_11.npz',
}

# Use L11 (last layer, paper main score V5_hidden_L11)
print(f"{'chrom':6}  {'n':>10}  {'p90':>7}  {'p99':>7}  {'p99.9':>7}  {'mean':>7}  {'std':>7}")
out = {}
for chrom, path in ATLASES.items():
    a = np.load(path)
    layers = list(a['target_layers'])
    li = layers.index(11) if 11 in layers else -1
    hn = a['signal'][0, li].astype(np.float32)
    hn = hn[np.isfinite(hn) & (hn > 0)]
    p90 = np.percentile(hn, 90)
    p99 = np.percentile(hn, 99)
    p999 = np.percentile(hn, 99.9)
    out[chrom] = {'n': int(len(hn)), 'p90': float(p90), 'p99': float(p99), 
                  'p99.9': float(p999), 'mean': float(hn.mean()), 'std': float(hn.std())}
    print(f"{chrom:6}  {len(hn):>10}  {p90:>7.3f}  {p99:>7.3f}  {p999:>7.3f}  {hn.mean():>7.3f}  {hn.std():>7.3f}")

# Paper's Comp 0 = top-9% (roughly), Comp 1 = top-1.5% by hn_norm at L11
# Verify these thresholds are consistent across chromosomes
print(f"\n>>> Thresholds consistent across chr1/chr10? <<<")
print(f"  p99 chr1 vs chr10: {out['chr1']['p99']:.3f} vs {out['chr10']['p99']:.3f}")
print(f"  → if within 5%, threshold is intrinsic to architecture, not training-data-specific")

with open('/root/autodl-tmp/bend_v4/results/comp01_v5_internal.json','w') as f:
    json.dump(out, f, indent=2)
print(f"\n[saved] comp01_v5_internal.json")
