"""
Reproduce cCRE AUC from V5-Large atlas (no hidden 640d needed).
Strict OOD chr1↔chr10, multi-feature LR probe.
"""
import os, gzip, numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold

GENOME = '/root/autodl-fs/FDM-v2/data/hg38_v2'
CCRE   = '/autodl-fs/data/GRCh38-cCREs.bed'
ATLAS_DIR = '/autodl-fs/data/atlas'
BIN = 200

def load_yv(chrom):
    fp = f'{GENOME}/{chrom}.fa.gz'
    parts = []
    with gzip.open(fp, 'rt') as f:
        for line in f:
            if not line.startswith('>'): parts.append(line.strip().upper())
    seq = ''.join(parts); L = len(seq); nb = L // BIN
    print(f"  {chrom}: L={L:,}, nb={nb:,}")
    sa = np.array(list(seq))
    nf = np.array([(sa[i*BIN:(i+1)*BIN] == 'N').sum() / BIN for i in range(nb)])
    valid = nf < 0.5
    mask = np.zeros(L, dtype=bool)
    with open(CCRE) as f:
        for line in f:
            p = line.strip().split('\t')
            if p[0] == chrom:
                s, e = int(p[1]), int(p[2])
                mask[s:min(e, L)] = True
    y = np.array([mask[i*BIN:(i+1)*BIN].any() for i in range(nb)])
    return y, valid

def atlas_to_bins(atlas_path, n_bins):
    """Convert per-bp signal (4 sigs, 4 layers, L bp) to per-200bp-bin features (n_bins, 16)."""
    print(f"  Loading {atlas_path}...")
    a = np.load(atlas_path)
    print(f"    signal_names: {a['signal_names']}")
    print(f"    target_layers: {a['target_layers']}")
    sig = a['signal']  # (4 sigs, 4 layers, L)
    n_sig, n_layer, L = sig.shape
    
    # Aggregate to 200bp bins by mean
    print(f"    Aggregating to {n_bins} bins of {BIN}bp...")
    feat = np.zeros((n_bins, n_sig * n_layer), dtype=np.float32)
    for si in range(n_sig):
        for li in range(n_layer):
            s = sig[si, li, :n_bins*BIN].reshape(n_bins, BIN).mean(axis=1)
            feat[:, si*n_layer + li] = s
    return feat

print("="*70)
print("cCRE AUC from V5-Large atlas (chr1+chr10 strict OOD)")
print("="*70)

# === chr1 ===
print("\nLoading chr1 labels...")
y1, v1 = load_yv('chr1')
nb1 = len(y1)
X1 = atlas_to_bins(f'{ATLAS_DIR}/V5_LARGE_12L_ALL_SIGNALS_chr1_layers0_3_6_11.npz', nb1)
print(f"chr1 features: {X1.shape}")

# === chr10 ===
print("\nLoading chr10 labels...")
y10, v10 = load_yv('chr10')
nb10 = len(y10)
X10 = atlas_to_bins(f'{ATLAS_DIR}/V5_LARGE_12L_ALL_SIGNALS_chr10_layers0_3_6_11.npz', nb10)
print(f"chr10 features: {X10.shape}")

print(f"\nchr1: valid={v1.sum():,}, cCRE+={((y1)&v1).sum():,}")
print(f"chr10: valid={v10.sum():,}, cCRE+={((y10)&v10).sum():,}")

# === Strict chr10 → chr1 ===
print("\n--- Strict chr10 → chr1 ---")
Xt, yt = X10[v10], y10[v10]
Xe, ye = X1[v1], y1[v1]
np.random.seed(42)
if len(Xt) > 200000:
    idx = np.random.choice(len(Xt), 200000, replace=False)
    Xt, yt = Xt[idx], yt[idx]
clf = Pipeline([('s', StandardScaler()), ('lr', LogisticRegression(C=1.0, max_iter=5000))])
clf.fit(Xt, yt)
pred = clf.predict_proba(Xe)[:, 1]
auc_10_1 = roc_auc_score(ye, pred); ap_10_1 = average_precision_score(ye, pred)
print(f"  AUC = {auc_10_1:.4f}  AP = {ap_10_1:.4f}")

# === Strict chr1 → chr10 ===
print("\n--- Strict chr1 → chr10 ---")
Xt, yt = X1[v1], y1[v1]
Xe, ye = X10[v10], y10[v10]
if len(Xt) > 200000:
    idx = np.random.choice(len(Xt), 200000, replace=False)
    Xt, yt = Xt[idx], yt[idx]
clf = Pipeline([('s', StandardScaler()), ('lr', LogisticRegression(C=1.0, max_iter=5000))])
clf.fit(Xt, yt)
pred = clf.predict_proba(Xe)[:, 1]
auc_1_10 = roc_auc_score(ye, pred); ap_1_10 = average_precision_score(ye, pred)
print(f"  AUC = {auc_1_10:.4f}  AP = {ap_1_10:.4f}")

# === chr10 5-fold CV ===
print("\n--- chr10 5-fold within-chrom CV ---")
Xv, yv = X10[v10], y10[v10]
if len(Xv) > 200000:
    idx = np.random.choice(len(Xv), 200000, replace=False)
    Xv, yv = Xv[idx], yv[idx]
kf = KFold(5, shuffle=True, random_state=42)
aucs = []
for fold_i, (tr, te) in enumerate(kf.split(Xv)):
    clf = Pipeline([('s', StandardScaler()), ('lr', LogisticRegression(C=1.0, max_iter=5000))])
    clf.fit(Xv[tr], yv[tr])
    pred = clf.predict_proba(Xv[te])[:, 1]
    aucs.append(roc_auc_score(yv[te], pred))
    print(f"  Fold {fold_i+1}: AUC = {aucs[-1]:.4f}")
print(f"  Mean: {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")

print("\n" + "="*70)
print("Final cCRE AUC summary (atlas-based, 16-dim 4sig×4layer scalar features):")
print("="*70)
print(f"  chr10 → chr1 strict OOD:  AUC = {auc_10_1:.4f}")
print(f"  chr1 → chr10 strict OOD:  AUC = {auc_1_10:.4f}")
print(f"  chr10 5-fold CV:          AUC = {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")
print(f"\nNote: Paper Fig X 0.7574 used L3+L6+L11 raw 1920d hidden states.")
print(f"This atlas-based 16-dim is a sanity check using SCALAR signals only.")
print(f"Expected: 0.65-0.72 with 16 scalars (hidden 1920d should be higher).")

import json
with open('/root/autodl-tmp/cCRE_from_atlas_results.json', 'w') as f:
    json.dump({
        'chr10_to_chr1_AUC': float(auc_10_1),
        'chr10_to_chr1_AP': float(ap_10_1),
        'chr1_to_chr10_AUC': float(auc_1_10),
        'chr1_to_chr10_AP': float(ap_1_10),
        'chr10_cv_AUC_mean': float(np.mean(aucs)),
        'chr10_cv_AUC_std': float(np.std(aucs)),
        'features': '16-dim scalar (4 signals × 4 layers from atlas)',
        'note': 'Faster sanity check; paper Fig used 1920d hidden states for higher AUC'
    }, f, indent=2)
print("\n✓ Results saved: /root/autodl-tmp/cCRE_from_atlas_results.json")
