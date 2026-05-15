"""
Cross-architecture position overlap audit (paper Pillar 2 final).

Compare:
  V5-Large 30M chr10 L11 hidden_norm (per-position, 134M positions)
  v3.11 88M chr10 L11 hidden_norm (per-200bp-bin, 669K bins)

Reduce V5-Large to bins (mean over 200bp) for fair comparison.
Then compute Comp 0 = top-9% by hidden_norm, Comp 1 = top-1.5%.

Overlap analysis:
  if overlap == expected_random → architectures pick same positions
  if overlap >> expected → models agree on hot-spots
  if overlap << expected → models pick DIFFERENT hot-spots (paper claim)
"""
import numpy as np, json
from scipy import stats

# Load v3.11 chr10
print("[1/4] Loading v3.11 chr10 atlas...")
v311 = np.load('/root/autodl-tmp/v3_11_atlases/v311_chr10_atlas.npz', allow_pickle=True)
v311_L11 = v311['hn_L11_bins']
v311_cov = v311['coverage']
N_BINS = len(v311_L11)
print(f"  v3.11: {N_BINS} bins, covered={int(v311_cov[:N_BINS].sum())}")

# Filter to covered bins (non-zero)
v311_mask = (v311_cov[:N_BINS] > 0) & (v311_L11 > 0)
print(f"  v3.11 valid bins: {v311_mask.sum()}")

# Load V5-Large chr10
print("\n[2/4] Loading V5-Large chr10 atlas...")
v5 = np.load('/root/autodl-tmp/exp3_zenodo/atlases/V5_LARGE_12L_ALL_SIGNALS_chr10_layers0_3_6_11.npz')
v5_layers = list(v5['target_layers'])
v5_L11_idx = v5_layers.index(11)
v5_L11_pos = v5['signal'][0, v5_L11_idx]  # ch=0 hidden_norm, L11
print(f"  V5-Large per-pos: {len(v5_L11_pos)}")

# Bin V5 to 200bp resolution
print("\n[3/4] Binning V5-Large to 200bp...")
N_POS = len(v5_L11_pos)
N_V5_BINS = N_POS // 200
v5_L11_bins = np.zeros(N_V5_BINS, dtype=np.float32)
for i in range(N_V5_BINS):
    chunk = v5_L11_pos[i*200:(i+1)*200]
    chunk = chunk[chunk > 0]  # filter non-zero
    if len(chunk) > 0:
        v5_L11_bins[i] = chunk.mean()
v5_mask = v5_L11_bins > 0
print(f"  V5 bins (200bp): {N_V5_BINS}, valid: {v5_mask.sum()}")

# Align to common length
COMMON_N = min(N_BINS, N_V5_BINS)
print(f"  Common bins: {COMMON_N}")
v311_L11_aligned = v311_L11[:COMMON_N]
v311_mask_aligned = v311_mask[:COMMON_N]
v5_L11_aligned = v5_L11_bins[:COMMON_N]
v5_mask_aligned = v5_mask[:COMMON_N]

# Both-valid mask
both_valid = v311_mask_aligned & v5_mask_aligned
N_VALID = int(both_valid.sum())
print(f"  Both-valid bins: {N_VALID}")

# Compute Comp 0 (top-9%) and Comp 1 (top-1.5%) per model
print("\n[4/4] Comp 0 / Comp 1 overlap audit...")
out = {}
for comp, frac in [('Comp_0_top9pct', 0.09), ('Comp_1_top1.5pct', 0.015)]:
    v311_th = np.percentile(v311_L11_aligned[both_valid], 100*(1-frac))
    v5_th = np.percentile(v5_L11_aligned[both_valid], 100*(1-frac))
    
    v311_pos_mask = (v311_L11_aligned > v311_th) & both_valid
    v5_pos_mask = (v5_L11_aligned > v5_th) & both_valid
    
    n_v311 = int(v311_pos_mask.sum())
    n_v5 = int(v5_pos_mask.sum())
    n_overlap = int((v311_pos_mask & v5_pos_mask).sum())
    
    expected_overlap = (n_v311 * n_v5) / N_VALID
    fold_random = n_overlap / expected_overlap if expected_overlap > 0 else 0
    
    # Hypergeometric test for significance
    p_hyper = stats.hypergeom.sf(n_overlap-1, N_VALID, n_v311, n_v5)
    
    out[comp] = {
        'frac_target': frac,
        'v311_th_L11': float(v311_th), 'v5_th_L11': float(v5_th),
        'n_v311_pos': n_v311, 'n_v5_pos': n_v5,
        'n_overlap': n_overlap, 'expected_random': float(expected_overlap),
        'fold_random': float(fold_random),
        'p_hyper': float(p_hyper),
    }
    print()
    print(comp + " (top " + format(frac*100, '.1f') + "%):")
    print("  v3.11 88M:  n=" + str(n_v311) + ", threshold=" + format(v311_th, '.2f'))
    print("  V5-Large:   n=" + str(n_v5) + ", threshold=" + format(v5_th, '.2f'))
    print("  Overlap:    " + str(n_overlap) + " (expected " + format(expected_overlap, '.0f') +
          ", fold=" + format(fold_random, '.3f') + "×)")
    print("  Hypergeom p: " + format(p_hyper, '.3e'))
    if fold_random < 0.1:
        print("  → STRONG architecture-specific picking (paper claim ~0.03×)")
    elif fold_random < 0.5:
        print("  → moderate divergence between architectures")
    else:
        print("  → models agree (similar positions)")

# Also compute correlation between the two hn signals
print()
print("=== Bin-level correlation (v3.11 vs V5-Large hidden_norm L11) ===")
v311_valid = v311_L11_aligned[both_valid]
v5_valid = v5_L11_aligned[both_valid]
r_pearson, p_pearson = stats.pearsonr(v311_valid, v5_valid)
r_spearman, p_spearman = stats.spearmanr(v311_valid, v5_valid)
print("  Pearson r  = " + format(r_pearson, '.4f') + "  p = " + format(p_pearson, '.3e'))
print("  Spearman r = " + format(r_spearman, '.4f') + "  p = " + format(p_spearman, '.3e'))
out['correlation'] = {'pearson_r': float(r_pearson), 'spearman_r': float(r_spearman)}

json.dump(out, open('/root/autodl-tmp/bend_v4/results/v5_vs_v311_overlap.json','w'), indent=2)
print()
print("[saved] v5_vs_v311_overlap.json")
