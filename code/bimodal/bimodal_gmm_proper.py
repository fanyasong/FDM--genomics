"""
Proper bimodal distance via 2-component Gaussian Mixture.
Mode separation = |μ_1 - μ_2| / sqrt((σ_1² + σ_2²) / 2)
Or Bhattacharyya coefficient between the 2 components.
"""
import numpy as np, json
from sklearn.mixture import GaussianMixture

ATLAS_V5  = '/root/autodl-tmp/exp3_zenodo/atlases/V5_LARGE_12L_ALL_SIGNALS_chr10_layers0_3_6_11.npz'
ATLAS_V311 = '/root/autodl-tmp/v3_11_atlases/v311_chr10_atlas.npz'

def gmm_separation(x, n_sub=50000):
    """Return mode separation distance and weights via 2-comp GMM."""
    if len(x) > n_sub:
        x = np.random.RandomState(42).choice(x, n_sub, replace=False)
    # Remove outliers
    x = x[(x > np.percentile(x,0.5)) & (x < np.percentile(x,99.5))]
    gmm = GaussianMixture(n_components=2, random_state=42, max_iter=200).fit(x.reshape(-1,1))
    mus = sorted(gmm.means_.flatten())
    var_sum = gmm.covariances_.flatten().sum()
    sep = (mus[1] - mus[0]) / np.sqrt(var_sum / 2)
    weights = sorted(gmm.weights_)
    # Bhattacharyya distance between the two Gaussians
    s1, s2 = gmm.covariances_.flatten()
    m1, m2 = gmm.means_.flatten()
    bhatt = 0.25*np.log(0.25*(s1/s2 + s2/s1 + 2)) + 0.25*(m1-m2)**2/(s1+s2)
    return float(sep), float(weights[1]/weights[0]), float(bhatt)

print("=" * 70)
print("Proper bimodal: 2-component GMM mode separation")
print("=" * 70)
out = {}

# V5-Large L11 chr10
v5 = np.load(ATLAS_V5)
v5_L11 = v5['signal'][0, list(v5['target_layers']).index(11)]
v5_L11 = v5_L11[np.isfinite(v5_L11) & (v5_L11 > 0)].astype(np.float32)
sep_v5, wr_v5, bh_v5 = gmm_separation(v5_L11)
print(f"  V5-Large 30M chr10 L11: sep={sep_v5:.3f}σ  weight_ratio={wr_v5:.2f}  bhatt={bh_v5:.3f}")
out['v5_large_L11'] = {'sep_sigma': sep_v5, 'weight_ratio': wr_v5, 'bhatt': bh_v5}

# v3.11 L11 chr10
v311 = np.load(ATLAS_V311, allow_pickle=True)
v311_L11 = v311['hn_L11_bins'][v311['coverage'][:len(v311['hn_L11_bins'])]>0]
v311_L11 = v311_L11[v311_L11 > 0]
sep_311, wr_311, bh_311 = gmm_separation(v311_L11)
print(f"  v3.11 88M chr10 L11:    sep={sep_311:.3f}σ  weight_ratio={wr_311:.2f}  bhatt={bh_311:.3f}")
out['v311_88M_L11'] = {'sep_sigma': sep_311, 'weight_ratio': wr_311, 'bhatt': bh_311}

print()
print("Bhattacharyya interpretation: higher = more separated modes")
print("  > 0.5: clearly bimodal")
print("  > 1.0: strong bimodality")
print("  > 2.0: very strong bimodality")

json.dump(out, open('/root/autodl-tmp/bend_v4/results/bimodal_gmm.json','w'), indent=2)
print(f"\n[saved] bimodal_gmm.json")
