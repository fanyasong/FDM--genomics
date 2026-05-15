#!/usr/bin/env python3
"""
Cross-architecture bimodal distance — from BEND test-set cached embeddings.
Computes: for each model, the bimodal distance d on hidden_norm distribution.
Paper claim: FDM 88M sharp bimodal (d 0.84-0.90), NT 0.44, Hyena 0.19.
"""
import os, glob, json
import numpy as np

CACHE = '/root/autodl-tmp/bend_v4/cache'
# Look at test set caches that survive
patterns = ['*_cpg_methylation_test.meta.json',
            '*_chromatin_accessibility_test.meta.json',
            '*_histone_modification_test.meta.json']

print(f"{'model':12} {'task':30} {'shape':>20} {'hn_mean':>9} {'hn_std':>9} {'bimodal_d':>10}")
print("=" * 100)
results = {}
for pat in patterns:
    for meta_path in sorted(glob.glob(os.path.join(CACHE, pat))):
        meta = json.load(open(meta_path))
        prefix = meta_path.replace('.meta.json','')
        try:
            arr = np.memmap(prefix+'.dat', mode='r',
                           dtype=meta['dtype'], shape=tuple(meta['shape']))
        except: continue
        # hidden norm per position averaged over seq
        # sample N=5000 to keep CPU fast
        N = min(5000, arr.shape[0])
        idx = np.random.RandomState(42).choice(arr.shape[0], N, replace=False)
        sub = np.asarray(arr[idx]).astype(np.float32)
        hn = np.linalg.norm(sub, axis=-1)   # (N, L)
        hn_mean = hn.mean(axis=-1)           # (N,) per-sample mean hn
        # bimodal: 1D Hartigan dip / or Cohen-style 2-cluster distance
        # simple: standardize, then sort, find largest gap in middle 60% percentile range
        hn_z = (hn_mean - hn_mean.mean()) / (hn_mean.std() + 1e-9)
        sorted_z = np.sort(hn_z)
        # Get 20th-80th percentile range
        p20 = sorted_z[int(0.2*N)]
        p80 = sorted_z[int(0.8*N)]
        # Bimodal distance = standardised diff between modes (top 10% vs bottom 10%)
        top10 = hn_mean[hn_mean >= np.percentile(hn_mean, 90)].mean()
        bot10 = hn_mean[hn_mean <= np.percentile(hn_mean, 10)].mean()
        bimodal_d = (top10 - bot10) / hn_mean.std()
        
        name = os.path.basename(prefix)
        parts = name.split('_')
        model = parts[0]
        task = '_'.join(parts[1:-1])
        print(f"{model:12} {task:30} {str(meta['shape'][:2]+(meta['shape'][-1],)):>20} "
              f"{hn_mean.mean():>9.3f} {hn_mean.std():>9.3f} {bimodal_d:>10.3f}")
        results[f"{model}_{task}"] = {
            'shape': list(meta['shape']),
            'hn_mean_of_means': float(hn_mean.mean()),
            'hn_std_of_means': float(hn_mean.std()),
            'bimodal_distance_top10_bot10': float(bimodal_d),
        }

with open('/root/autodl-tmp/bend_v4/results/bimodal_cross_arch.json','w') as f:
    json.dump(results, f, indent=2)
print(f"\n[saved] bimodal_cross_arch.json")
print("\n=== Paper claim reference (from v3.11 88M chr10 atlas) ===")
print("  FDM    : bimodal d 0.84-0.90 (sharp)")
print("  NT-500M: bimodal d ~0.44")
print("  Hyena  : bimodal d ~0.19")
print("If our BEND embedding-cache numbers match → cross-architecture sparsity REPLICATED")
