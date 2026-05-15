#!/usr/bin/env python3
"""V5 probing v2 — uses real cCRE BED."""
import os, json, time
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import pysam

ATLAS = "/root/autodl-tmp/exp3_zenodo/atlases/V5_LARGE_12L_ALL_SIGNALS_chr10_layers0_3_6_11.npz"
FASTA = "/root/autodl-tmp/fasta/chr10.fa"
CCRE_PATHS = [
    "/autodl-fs/data/GRCh38-cCREs.bed",
    "/root/autodl-fs/atlas/GRCh38-cCREs.bed",
    "/root/autodl-fs/data/GRCh38-cCREs.bed",
    "/root/autodl-fs/FDM-v2/data/GRCh38-cCREs.bed",
]
CCRE_BED = next((p for p in CCRE_PATHS if os.path.exists(p)), None)
if CCRE_BED is None:
    print("[FATAL] cCRE BED not found"); raise SystemExit(1)
print(f"Using cCRE BED: {CCRE_BED}")

OUT_DIR = "/root/autodl-tmp/boltz_rerun/scripts_rebuttal/mechanism_results"
os.makedirs(OUT_DIR, exist_ok=True)
N_BINS = 100_000
WIN = 200
SEED = 42
RNG = np.random.default_rng(SEED)

# 1. Load atlas + sample bins
atlas = np.load(ATLAS)
sig = atlas['signal'][0, 3, :].astype(np.float32)
chrom_len = len(sig)
candidates = np.arange(10_000_000, chrom_len - 10_000_000 - WIN, WIN)
bin_starts = np.sort(RNG.choice(candidates, size=N_BINS, replace=False))
v5 = np.array([sig[s:s+WIN].mean() for s in bin_starts], dtype=np.float32)
print(f"V5_hidden_L11: mean={v5.mean():.2f}")

# 2. Sequence features
fa = pysam.FastaFile(FASTA)
def feat_row(seq):
    n = len(seq)
    if n == 0: return np.zeros(10)
    s = seq.upper()
    gc = (s.count('G')+s.count('C'))/n
    cpg_o = sum(1 for i in range(n-1) if s[i]=='C' and s[i+1]=='G')
    cpg_oe = cpg_o / max(s.count('C')*s.count('G')/n, 1e-6)
    def H(k):
        if n < k: return 0
        c = Counter(s[i:i+k] for i in range(n-k+1))
        p = np.array(list(c.values()))/sum(c.values())
        return float(-(p*np.log2(p+1e-12)).sum())
    h2,h3,h4 = H(2),H(3),H(4)
    cnt = Counter(s); p = np.array(list(cnt.values()))/n
    lc = float(-(p*np.log2(p+1e-12)).sum())/2
    di_GC = sum(1 for i in range(n-1) if s[i:i+2] in ['GC','CG'])/max(n-1,1)
    di_AT = sum(1 for i in range(n-1) if s[i:i+2] in ['AT','TA'])/max(n-1,1)
    di_AA = sum(1 for i in range(n-1) if s[i:i+2] in ['AA','TT'])/max(n-1,1)
    return [gc, cpg_oe, h2, h3, h4, lc, di_GC, di_AT, di_AA, gc*cpg_oe]

print("Computing features ...")
t0 = time.time()
X_seq = np.array([feat_row(fa.fetch("chr10", int(s), int(s+WIN))) for s in bin_starts], dtype=np.float32)
print(f"  done in {time.time()-t0:.0f}s")

# 3. cCRE labels
print("Building cCRE labels ...")
ivs = []
class_map = {}
with open(CCRE_BED) as f:
    for line in f:
        if line.startswith('#'): continue
        parts = line.strip().split('\t')
        if len(parts) < 3 or parts[0] not in ('chr10', '10'): continue
        try:
            s, e = int(parts[1]), int(parts[2])
            ivs.append((s, e))
            cls = parts[5] if len(parts) > 5 else 'unknown'
            class_map[(s,e)] = cls
        except: pass
print(f"  {len(ivs):,} chr10 cCREs loaded")

mask_full = np.zeros(chrom_len, dtype=bool)
for s, e in ivs:
    mask_full[s:min(e, chrom_len)] = True
y_ccre = np.array([mask_full[s:s+WIN].any() for s in bin_starts], dtype=int)
y_gci  = ((X_seq[:, 0] > 0.55) & (X_seq[:, 1] > 0.6)).astype(int)
print(f"  cCRE+: {y_ccre.sum():,} ({y_ccre.mean()*100:.1f}%)")
print(f"  GC island+: {y_gci.sum():,} ({y_gci.mean()*100:.1f}%)")

# 4. Probe
kf = KFold(5, shuffle=True, random_state=SEED)
print(f"\n{'Probe':<12} {'pos%':<6} {'AUC_seq':<10} {'AUC_v5':<10} {'AUC_comb':<10} {'ΔAUC_v5_adds':<14}")
print("-"*70)

results = {}
for pname, y in [('cCRE', y_ccre), ('GC_island', y_gci)]:
    if y.sum() < 100: continue
    auc_seq, auc_v5, auc_comb = [], [], []
    X_v5 = v5.reshape(-1,1)
    X_comb = np.hstack([X_seq, X_v5])
    for tr, te in kf.split(X_seq):
        sc1 = StandardScaler().fit(X_seq[tr])
        m1 = LogisticRegression(C=1, max_iter=5000).fit(sc1.transform(X_seq[tr]), y[tr])
        auc_seq.append(roc_auc_score(y[te], m1.predict_proba(sc1.transform(X_seq[te]))[:,1]))
        sc2 = StandardScaler().fit(X_v5[tr])
        m2 = LogisticRegression(C=1, max_iter=5000).fit(sc2.transform(X_v5[tr]), y[tr])
        auc_v5.append(roc_auc_score(y[te], m2.predict_proba(sc2.transform(X_v5[te]))[:,1]))
        sc3 = StandardScaler().fit(X_comb[tr])
        m3 = LogisticRegression(C=1, max_iter=5000).fit(sc3.transform(X_comb[tr]), y[tr])
        auc_comb.append(roc_auc_score(y[te], m3.predict_proba(sc3.transform(X_comb[te]))[:,1]))
    delta = np.mean(auc_comb) - np.mean(auc_seq)
    print(f"{pname:<12} {y.mean()*100:<6.1f} {np.mean(auc_seq):<10.4f} {np.mean(auc_v5):<10.4f} {np.mean(auc_comb):<10.4f} +{delta:.4f}")
    results[pname] = {'pos_freq':float(y.mean()), 'AUC_seq':float(np.mean(auc_seq)),
                      'AUC_v5':float(np.mean(auc_v5)), 'AUC_comb':float(np.mean(auc_comb)),
                      'delta':float(delta)}

# 5. Per-class
print(f"\nPer-cCRE-class AUC (V5 alone):")
class_counts = Counter(class_map.values())
for cls, count in class_counts.most_common(8):
    if count < 100: continue
    cmask = np.zeros(chrom_len, dtype=bool)
    for (s,e), c in class_map.items():
        if c == cls: cmask[s:min(e, chrom_len)] = True
    y_cls = np.array([cmask[s:s+WIN].any() for s in bin_starts], dtype=int)
    if y_cls.sum() < 50: continue
    a_v5, a_seq = [], []
    X_v5 = v5.reshape(-1,1)
    for tr, te in kf.split(X_v5):
        sc = StandardScaler().fit(X_v5[tr])
        m = LogisticRegression(C=1, max_iter=5000).fit(sc.transform(X_v5[tr]), y_cls[tr])
        a_v5.append(roc_auc_score(y_cls[te], m.predict_proba(sc.transform(X_v5[te]))[:,1]))
        sc2 = StandardScaler().fit(X_seq[tr])
        m2 = LogisticRegression(C=1, max_iter=5000).fit(sc2.transform(X_seq[tr]), y_cls[tr])
        a_seq.append(roc_auc_score(y_cls[te], m2.predict_proba(sc2.transform(X_seq[te]))[:,1]))
    print(f"  {cls:<24} n+={y_cls.sum():4d}  AUC_seq={np.mean(a_seq):.3f}  AUC_v5={np.mean(a_v5):.3f}")
    results[f'class_{cls}'] = {'n_pos':int(y_cls.sum()), 'AUC_seq':float(np.mean(a_seq)), 'AUC_v5':float(np.mean(a_v5))}

with open(f"{OUT_DIR}/probing_v2_results.json", 'w') as f:
    json.dump({'cCRE_BED':CCRE_BED, 'results':results}, f, indent=2)

# Final interpretation
print(f"\n{'='*70}\nINTERPRETATION\n{'='*70}")
if 'cCRE' in results:
    auc = results['cCRE']['AUC_v5']
    delta = results['cCRE']['delta']
    print(f"\nV5 alone predicts cCRE at AUC = {auc:.3f}")
    if auc > 0.75: print("  ✓✓✓ STRONGLY learned cCRE identity")
    elif auc > 0.65: print("  ✓✓  Moderately learned cCRE")
    elif auc > 0.55: print("  ✓   Weakly learned cCRE")
    else: print("  ✗   Has NOT learned cCRE")
    print(f"V5 adds {delta:+.4f} over sequence-alone")
    if delta > 0.03: print("  ✓ V5 captures info beyond sequence")
    elif delta > 0.005: print("  ~ V5 minor extra")
    else: print("  ✗ V5 adds nothing beyond sequence")
