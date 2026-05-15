#!/usr/bin/env python3
"""
V5 Probing Classifier — Direct Test of "What V5 Learned"
==========================================================
The mechanism analysis (S30) showed V5_hidden_L11 has 61% residual variance
not explained by simple sequence features. This script asks the FORWARD
question: does V5_hidden_L11 PREDICT biological labels?

Standard interpretability protocol from Anthropic / DeepMind / OpenAI papers:
  1. Take the model's internal representation as input feature
  2. Train a SIMPLE classifier (logistic regression) on it
  3. AUC tells you whether that biological concept is encoded

If V5_hidden_L11 ALONE (1 dim) predicts cCRE labels at AUC > 0.7, that's
already strong evidence V5 has learned 'this is a regulatory element'.

Pre-registered probes (frozen 2026-05-09):
  P1: cCRE classification — "is this 200bp a cCRE?"
  P2: TSS-proximal — "is this within 5kb of a TSS?"
  P3: GC island — "is this a GC island (GC>0.55, CpG OE>0.6)?"
  P4: Repeat-class — "is this in a SINE/LINE/Simple repeat?"
  P5: Gene body — "is this within a gene body?"

For each probe, report AUC at three feature settings:
  (a) Sequence-only baseline (GC + k-mer + shape; same as S30)
  (b) V5_hidden_L11 alone (1 dim)
  (c) V5_hidden_L11 + sequence features

If V5_hidden_L11 ADDS to the sequence-only baseline -> V5 has learned
something not in the basic features. If it does NOT add, V5 = basic features.

Output: probing_results.json + bar chart.
"""
import os, json, time
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import pysam

PRE_REG_HASH = "2026-05-09:V5_probing:cCRE+TSS+GCisland+repeat+genebody"
print(f"[PRE-REG] {PRE_REG_HASH}\n")

ATLAS = "/root/autodl-tmp/exp3_zenodo/atlases/V5_LARGE_12L_ALL_SIGNALS_chr10_layers0_3_6_11.npz"
FASTA = "/root/autodl-tmp/fasta/chr10.fa"
CCRE_BED = "/root/autodl-fs/FDM-v2/data/encode_cCRE_GRCh38.bed"  # may not exist
REFGENE_BED = "/root/autodl-fs/FDM-v2/data/refGene_chr10.bed"  # may not exist
REPEATMASKER_BED = "/root/autodl-fs/FDM-v2/data/rmsk_chr10.bed"
OUT_DIR = "/root/autodl-tmp/boltz_rerun/scripts_rebuttal/mechanism_results"
N_BINS = 100_000
WIN = 200
SEED = 42
RNG = np.random.default_rng(SEED)
os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================
# 1. Load atlas + sample bins
# ============================================================
print("[1/6] Loading atlas + sampling bins ...")
atlas = np.load(ATLAS)
sig = atlas['signal'][0, 3, :].astype(np.float32)  # hidden_norm[L11]
chrom_len = len(sig)

candidates = np.arange(10_000_000, chrom_len - 10_000_000 - WIN, WIN)
bin_starts = np.sort(RNG.choice(candidates, size=N_BINS, replace=False))
bin_centres = bin_starts + WIN // 2
v5 = np.array([sig[s:s+WIN].mean() for s in bin_starts], dtype=np.float32)
print(f"  V5_hidden_L11 (window mean): {v5.mean():.2f} ± {v5.std():.2f}")

# ============================================================
# 2. Compute sequence features (same as S30)
# ============================================================
print("[2/6] Computing sequence features ...")
fa = pysam.FastaFile(FASTA)

def feat_row(seq):
    n = len(seq)
    if n == 0: return np.zeros(10)
    s = seq.upper()
    gc = (s.count('G') + s.count('C')) / n
    cpg_o = sum(1 for i in range(n-1) if s[i]=='C' and s[i+1]=='G')
    cpg_oe = cpg_o / max(s.count('C')*s.count('G')/n, 1e-6)
    def H(k):
        if n < k: return 0
        c = Counter(s[i:i+k] for i in range(n-k+1))
        tot = sum(c.values())
        p = np.array(list(c.values()))/tot
        return float(-(p*np.log2(p+1e-12)).sum())
    h2,h3,h4 = H(2),H(3),H(4)
    cnt = Counter(s); p = np.array(list(cnt.values()))/n
    lc = float(-(p*np.log2(p+1e-12)).sum()) / 2
    di_GC = sum(1 for i in range(n-1) if s[i:i+2] in ['GC','CG'])/max(n-1,1)
    di_AT = sum(1 for i in range(n-1) if s[i:i+2] in ['AT','TA'])/max(n-1,1)
    di_AA = sum(1 for i in range(n-1) if s[i:i+2] in ['AA','TT'])/max(n-1,1)
    return [gc, cpg_oe, h2, h3, h4, lc, di_GC, di_AT, di_AA, gc*cpg_oe]

t0 = time.time()
X_seq = np.array([feat_row(fa.fetch("chr10", int(s), int(s+WIN))) for s in bin_starts], dtype=np.float32)
print(f"  features matrix: {X_seq.shape}, {time.time()-t0:.0f}s")

# ============================================================
# 3. Build label vectors for each probe
# ============================================================
print("[3/6] Building probe labels ...")

def load_bed_intervals(path, expected_chrom='chr10'):
    if not os.path.exists(path): return None
    intervals = []
    with open(path) as f:
        for line in f:
            if line.startswith('#'): continue
            parts = line.strip().split('\t')
            if len(parts) < 3: continue
            if parts[0] != expected_chrom and parts[0] != expected_chrom.replace('chr',''):
                continue
            try: intervals.append((int(parts[1]), int(parts[2])))
            except: pass
    return intervals

def overlaps(intervals, pos_centre, halfwin=100):
    """True if any interval overlaps the bin around pos_centre."""
    s, e = pos_centre - halfwin, pos_centre + halfwin
    if intervals is None: return None
    for ist, ied in intervals:
        if ist < e and ied > s: return True
    return False

probes = {}

# P1: cCRE
ccre_iv = load_bed_intervals(CCRE_BED)
if ccre_iv:
    probes['cCRE'] = np.array([overlaps(ccre_iv, int(c), WIN//2) for c in bin_centres], dtype=int)
    print(f"  cCRE positives: {probes['cCRE'].sum():,}/{N_BINS:,}")
else:
    print(f"  [WARN] cCRE BED not found at {CCRE_BED} — skipping P1")

# P2: TSS-proximal (within 5kb of refGene start)
refgene_iv = load_bed_intervals(REFGENE_BED)
if refgene_iv:
    # Use start of each interval as TSS proxy
    tss_pts = sorted(set(s for s,_ in refgene_iv))
    tss_arr = np.array(tss_pts)
    def near_tss(c, thresh=5000):
        idx = np.searchsorted(tss_arr, c)
        ds = []
        if idx > 0: ds.append(abs(c - tss_arr[idx-1]))
        if idx < len(tss_arr): ds.append(abs(c - tss_arr[idx]))
        return min(ds) <= thresh if ds else False
    probes['TSS_5kb'] = np.array([near_tss(int(c)) for c in bin_centres], dtype=int)
    probes['Genebody'] = np.array([overlaps(refgene_iv, int(c), WIN//2) for c in bin_centres], dtype=int)
    print(f"  TSS<5kb positives: {probes['TSS_5kb'].sum():,}/{N_BINS:,}")
    print(f"  Gene body positives: {probes['Genebody'].sum():,}/{N_BINS:,}")
else:
    print(f"  [WARN] refGene BED not found at {REFGENE_BED} — skipping P2/P5")

# P3: GC island (sequence-derived, always available)
probes['GC_island'] = ((X_seq[:, 0] > 0.55) & (X_seq[:, 1] > 0.6)).astype(int)
print(f"  GC island positives: {probes['GC_island'].sum():,}/{N_BINS:,}")

# P4: Repeat
rep_iv = load_bed_intervals(REPEATMASKER_BED)
if rep_iv:
    probes['Repeat'] = np.array([overlaps(rep_iv, int(c), WIN//2) for c in bin_centres], dtype=int)
    print(f"  Repeat positives: {probes['Repeat'].sum():,}/{N_BINS:,}")
else:
    print(f"  [WARN] RepeatMasker BED not found — skipping P4")

# ============================================================
# 4. Run probes
# ============================================================
print(f"\n[4/6] Running probes (5-fold CV) ...")
print(f"\n{'Probe':<15} {'pos_freq':<10} {'AUC_seq':<10} {'AUC_v5':<10} {'AUC_combined':<14} {'ΔAUC_v5_alone'}")
print("-" * 80)

results = {}
kf = KFold(5, shuffle=True, random_state=SEED)

for pname, y in probes.items():
    if y.sum() < 100 or y.sum() > N_BINS - 100:
        print(f"{pname}: too imbalanced, skipping")
        continue

    # Setting (a): sequence features only
    auc_seq = []
    for tr, te in kf.split(X_seq):
        m = LogisticRegression(C=1.0, max_iter=5000).fit(StandardScaler().fit_transform(X_seq[tr]), y[tr])
        # Apply same scaler to test
        sc = StandardScaler().fit(X_seq[tr])
        auc_seq.append(roc_auc_score(y[te], m.predict_proba(sc.transform(X_seq[te]))[:,1]))

    # Setting (b): V5 alone (1-dim)
    X_v5 = v5.reshape(-1, 1)
    auc_v5 = []
    for tr, te in kf.split(X_v5):
        m = LogisticRegression(C=1.0, max_iter=5000).fit(X_v5[tr], y[tr])
        auc_v5.append(roc_auc_score(y[te], m.predict_proba(X_v5[te])[:,1]))

    # Setting (c): V5 + sequence
    X_combined = np.hstack([X_seq, v5.reshape(-1,1)])
    auc_comb = []
    for tr, te in kf.split(X_combined):
        sc = StandardScaler().fit(X_combined[tr])
        m = LogisticRegression(C=1.0, max_iter=5000).fit(sc.transform(X_combined[tr]), y[tr])
        auc_comb.append(roc_auc_score(y[te], m.predict_proba(sc.transform(X_combined[te]))[:,1]))

    # Permutation null on V5 alone
    y_shuf = RNG.permutation(y)
    auc_null = []
    for tr, te in kf.split(X_v5):
        m = LogisticRegression(C=1.0, max_iter=5000).fit(X_v5[tr], y_shuf[tr])
        auc_null.append(roc_auc_score(y_shuf[te], m.predict_proba(X_v5[te])[:,1]))

    delta = np.mean(auc_comb) - np.mean(auc_seq)

    print(f"{pname:<15} {y.mean():<10.3f} {np.mean(auc_seq):<10.4f} {np.mean(auc_v5):<10.4f} "
          f"{np.mean(auc_comb):<14.4f} +{delta:.4f}")

    results[pname] = {
        'positive_freq': float(y.mean()),
        'AUC_seq_only': float(np.mean(auc_seq)),
        'AUC_v5_alone': float(np.mean(auc_v5)),
        'AUC_combined': float(np.mean(auc_comb)),
        'AUC_v5_null': float(np.mean(auc_null)),
        'delta_AUC_v5_adds': float(delta),
    }

# ============================================================
# 5. Save + interpret
# ============================================================
print(f"\n[5/6] Interpreting ...")

interpretations = []
for pname, r in results.items():
    if r['AUC_v5_alone'] > 0.7:
        msg = f"  ✓✓ {pname}: V5 ALONE predicts at AUC={r['AUC_v5_alone']:.3f} — V5 has STRONGLY learned this concept"
    elif r['AUC_v5_alone'] > 0.6:
        msg = f"  ✓  {pname}: V5 ALONE predicts at AUC={r['AUC_v5_alone']:.3f} — V5 has moderately learned this concept"
    elif r['delta_AUC_v5_adds'] > 0.02:
        msg = f"  +  {pname}: V5 adds {r['delta_AUC_v5_adds']:.3f} AUC over sequence baseline — V5 captures something extra"
    else:
        msg = f"  −  {pname}: V5 alone AUC={r['AUC_v5_alone']:.3f}, adds {r['delta_AUC_v5_adds']:.3f} — V5 has not learned this concept"
    print(msg)
    interpretations.append({pname: msg})

# ============================================================
# 6. Save
# ============================================================
out_path = f"{OUT_DIR}/probing_classifier_results.json"
with open(out_path, 'w') as fp:
    json.dump({
        'pre_reg_hash': PRE_REG_HASH,
        'n_bins': N_BINS,
        'results': results,
        'interpretations': interpretations,
    }, fp, indent=2)
print(f"\n[6/6] Results saved to {out_path}")

print("\n" + "="*70)
print("SUMMARY: What did V5_hidden_L11 actually learn?")
print("="*70)
for pname, r in sorted(results.items(), key=lambda kv: -kv[1]['AUC_v5_alone']):
    diff = r['AUC_v5_alone'] - 0.5
    bar = '█' * int(max(0, diff*40))
    print(f"  {pname:<15} V5-alone AUC = {r['AUC_v5_alone']:.3f}  {bar}")
