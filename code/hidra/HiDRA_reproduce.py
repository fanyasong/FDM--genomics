import numpy as np, pyBigWig
from scipy.stats import spearmanr

p_abs = np.load('/autodl-fs/data/entropy_layer_relative.npy')
print(f"Loaded: {p_abs.shape}", flush=True)

REGION_START = 10500000; REGION_END = 20000000
BIN = 200; RESAMPLE = 1000

p_norm = p_abs / (p_abs.mean(axis=1, keepdims=True) + 1e-8)
factor = RESAMPLE // BIN
n_1kb = p_norm.shape[0] // factor
p_1kb = p_norm[:n_1kb*factor].reshape(n_1kb, factor, 8).mean(axis=1)

bw = pyBigWig.open('/autodl-fs/data/GSE104001_HiDRA_RNAtoDNARatio_0.1Pseudocount.bw')
n_h = (REGION_END - REGION_START) // RESAMPLE
hidra = np.zeros(n_h)
for i in range(n_h):
    s = REGION_START + i * RESAMPLE
    v = bw.stats('chr22', s, s + RESAMPLE, type='mean')
    if v and v[0] is not None: hidra[i] = float(v[0])
bw.close()
valid = hidra > 0

n = min(p_1kb.shape[0], len(hidra))
p_1kb = p_1kb[:n]; hidra = hidra[:n]; valid = valid[:n]

print(f"Per-layer Spearman r:", flush=True)
LW = [8, 8, 16, 32, 64, 128, 256, 512]
for li in range(8):
    sig = p_1kb[:, li]
    v2 = valid & (sig != 0) & np.isfinite(sig)
    r, p = spearmanr(sig[v2], hidra[v2])
    print(f"  L{li+1} (win={LW[li]:>3}bp): r = {r:+.4f}  p = {p:.2e}  n = {v2.sum()}", flush=True)

import json
with open('/root/autodl-tmp/hidra_results.json', 'w') as f:
    json.dump({'L8_r': float(r), 'n': int(valid.sum())}, f, indent=2)
print("\n✓ HiDRA results saved", flush=True)
