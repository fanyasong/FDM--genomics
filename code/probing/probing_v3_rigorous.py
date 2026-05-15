#!/usr/bin/env python3
"""V5 Probing v3 — RIGOROUS: blocked-split + multi-chr + multi-channel + k-mer baseline + bootstrap CI."""
import os, sys, json, time, gzip
from collections import Counter
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
import pysam

PRE_REG_HASH = "2026-05-09:V5_probing_v3:blocked+multi_chr+multi_ch+kmer_base+bootCI"
print(f"[PRE-REG] {PRE_REG_HASH}\n")

ATLAS_DIR = "/root/autodl-tmp/exp3_zenodo/atlases"
FASTA_DIR = "/root/autodl-tmp/fasta"
FASTA_GZ_DIR = "/root/autodl-fs/FDM-v2/data/hg38_v2"
CCRE_BED = "/autodl-fs/data/GRCh38-cCREs.bed"
OUT_DIR = "/root/autodl-tmp/boltz_rerun/scripts_rebuttal/mechanism_results"
os.makedirs(OUT_DIR, exist_ok=True)

CHROMS = ['chr10', 'chr1', 'chr22']
N_BINS_PER_CHROM = 50_000
WIN = 200
SEED = 42
RNG = np.random.default_rng(SEED)

CHANNELS_TO_PROBE = [
    (0, 3, 'hidden_norm_L11'),
    (2, 3, 'W_p_L11'),
    (2, 1, 'W_p_L3'),
    (3, 0, 'KL_L0'),
]

def ungzip_fasta(chrom):
    out = f"{FASTA_DIR}/{chrom}.fa"
    if os.path.exists(out): return out
    src = f"{FASTA_GZ_DIR}/{chrom}.fa.gz"
    print(f"  decompressing {src} -> {out}")
    os.makedirs(FASTA_DIR, exist_ok=True)
    with gzip.open(src, 'rb') as fin, open(out, 'wb') as fout:
        import shutil; shutil.copyfileobj(fin, fout)
    return out

def feat_basic(seq):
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

def feat_kmer3(seq):
    s = seq.upper(); n = len(s)
    if n < 3: return np.zeros(64)
    bases = ['A','C','G','T']
    from itertools import product
    kidx = {''.join(p):i for i,p in enumerate(product(bases, repeat=3))}
    counts = np.zeros(64, dtype=np.float32)
    for i in range(n-2):
        kmer = s[i:i+3]
        if kmer in kidx: counts[kidx[kmer]] += 1
    total = max(counts.sum(), 1)
    return counts / total

def load_ccre(chrom, bed):
    ivs = []
    with open(bed) as f:
        for line in f:
            if line.startswith('#'): continue
            p = line.strip().split('\t')
            if len(p) < 3: continue
            if p[0] != chrom and p[0] != chrom.replace('chr',''): continue
            try: ivs.append((int(p[1]), int(p[2])))
            except: pass
    return ivs

all_results = {}

for chrom in CHROMS:
    print(f"\n{'='*70}\nProcessing {chrom}\n{'='*70}")
    atlas_path = f"{ATLAS_DIR}/V5_LARGE_12L_ALL_SIGNALS_{chrom}_layers0_3_6_11.npz"
    if not os.path.exists(atlas_path):
        print(f"  [SKIP] atlas missing"); continue
    fasta_path = ungzip_fasta(chrom)

    print(f"[1] Loading atlas ...")
    atlas = np.load(atlas_path)
    chrom_len = atlas['signal'].shape[2]
    candidates = np.arange(10_000_000, chrom_len - 10_000_000 - WIN, WIN)
    bin_starts = np.sort(RNG.choice(candidates, size=min(N_BINS_PER_CHROM, len(candidates)), replace=False))
    n_bins = len(bin_starts)
    print(f"  {chrom}: {chrom_len:,} bp, sampled {n_bins:,} bins")

    print(f"[2] Computing features ...")
    fa = pysam.FastaFile(fasta_path)
    t0 = time.time()
    X_basic = np.zeros((n_bins, 10), dtype=np.float32)
    X_kmer3 = np.zeros((n_bins, 64), dtype=np.float32)
    for i, s in enumerate(bin_starts):
        seq = fa.fetch(chrom, int(s), int(s+WIN))
        X_basic[i] = feat_basic(seq)
        X_kmer3[i] = feat_kmer3(seq)
        if (i+1) % 10000 == 0:
            print(f"    {i+1}/{n_bins} ({time.time()-t0:.0f}s)")
    X_seq = np.hstack([X_basic, X_kmer3])
    print(f"  X_seq: {X_seq.shape}")

    print(f"[3] Loading V5 channels ...")
    v5_signals = {}
    for ci, li, label in CHANNELS_TO_PROBE:
        sig = atlas['signal'][ci, li, :].astype(np.float32)
        v5 = np.array([sig[s:s+WIN].mean() for s in bin_starts], dtype=np.float32)
        v5_signals[label] = v5
        print(f"  {label}: mean={v5.mean():.3f}")

    print(f"[4] cCRE labels ...")
    ivs = load_ccre(chrom, CCRE_BED)
    print(f"  {len(ivs):,} cCREs")
    if len(ivs) == 0: continue
    mask = np.zeros(chrom_len, dtype=bool)
    for s, e in ivs: mask[s:min(e, chrom_len)] = True
    y = np.array([mask[s:s+WIN].any() for s in bin_starts], dtype=int)
    print(f"  cCRE+: {y.sum()}/{n_bins} ({y.mean()*100:.1f}%)")

    print(f"[5] Building 1Mb blocked-genomic split ...")
    BLOCK = 1_000_000
    bin_block = bin_starts // BLOCK
    blocks = np.unique(bin_block)
    RNG.shuffle(blocks)
    blocked_splits = []
    fold_size = len(blocks) // 5
    for fi in range(5):
        if fi < 4: te_b = blocks[fi*fold_size:(fi+1)*fold_size]
        else: te_b = blocks[fi*fold_size:]
        te = np.where(np.isin(bin_block, te_b))[0]
        tr = np.where(~np.isin(bin_block, te_b))[0]
        blocked_splits.append((tr, te))
    random_splits = list(KFold(5, shuffle=True, random_state=SEED).split(np.arange(n_bins)))

    print(f"\n[6] Probing 4 channels x 2 splits ...")
    print(f"\n{'channel':<22} {'split':<8} {'AUC_seq':<8} {'AUC_v5':<8} {'AUC_comb':<10} {'delta':<10} {'CI95':<22}")
    print("-"*90)
    
    results = {}
    for split_name, splits in [('random', random_splits), ('blocked', blocked_splits)]:
        # Sequence baseline
        auc_seq_folds = []
        for tr, te in splits:
            sc = StandardScaler().fit(X_seq[tr])
            m = LogisticRegression(C=1.0, max_iter=5000).fit(sc.transform(X_seq[tr]), y[tr])
            auc_seq_folds.append(roc_auc_score(y[te], m.predict_proba(sc.transform(X_seq[te]))[:,1]))
        auc_seq_mean = np.mean(auc_seq_folds)

        for ci, li, label in CHANNELS_TO_PROBE:
            X_v5 = v5_signals[label].reshape(-1,1)
            X_comb = np.hstack([X_seq, X_v5])
            auc_v5_folds, auc_comb_folds = [], []
            for tr, te in splits:
                sc = StandardScaler().fit(X_v5[tr])
                m = LogisticRegression(C=1.0, max_iter=5000).fit(sc.transform(X_v5[tr]), y[tr])
                auc_v5_folds.append(roc_auc_score(y[te], m.predict_proba(sc.transform(X_v5[te]))[:,1]))
                sc = StandardScaler().fit(X_comb[tr])
                m = LogisticRegression(C=1.0, max_iter=5000).fit(sc.transform(X_comb[tr]), y[tr])
                auc_comb_folds.append(roc_auc_score(y[te], m.predict_proba(sc.transform(X_comb[te]))[:,1]))
            auc_v5_mean = np.mean(auc_v5_folds)
            auc_comb_mean = np.mean(auc_comb_folds)
            delta = auc_comb_mean - auc_seq_mean
            
            # Bootstrap CI on delta
            boot = []
            for _ in range(1000):
                idx = RNG.choice(5, size=5, replace=True)
                d = np.mean([auc_comb_folds[i] for i in idx]) - np.mean([auc_seq_folds[i] for i in idx])
                boot.append(d)
            cl, ch = np.percentile(boot, [2.5, 97.5])
            print(f"{label:<22} {split_name:<8} {auc_seq_mean:<8.4f} {auc_v5_mean:<8.4f} {auc_comb_mean:<10.4f} +{delta:<8.4f} [{cl:+.3f},{ch:+.3f}]")
            results[f"{label}_{split_name}"] = {
                'AUC_seq':auc_seq_mean, 'AUC_v5':auc_v5_mean, 'AUC_comb':auc_comb_mean,
                'delta':float(delta), 'CI_low':float(cl), 'CI_high':float(ch),
            }
    all_results[chrom] = results

# Summary
print(f"\n\n{'='*100}\nFINAL SUMMARY: V5 ΔAUC over k-mer baseline\n{'='*100}")
print(f"{'channel':<22} {'chrom':<8} {'random Δ':<22} {'blocked Δ':<22} {'leakage drop':<14}")
print("-"*100)
summary = []
for chrom in CHROMS:
    if chrom not in all_results: continue
    for ci, li, label in CHANNELS_TO_PROBE:
        rk, bk = f"{label}_random", f"{label}_blocked"
        if rk not in all_results[chrom] or bk not in all_results[chrom]: continue
        r, b = all_results[chrom][rk], all_results[chrom][bk]
        rstr = f"+{r['delta']:.4f} [{r['CI_low']:+.3f},{r['CI_high']:+.3f}]"
        bstr = f"+{b['delta']:.4f} [{b['CI_low']:+.3f},{b['CI_high']:+.3f}]"
        drop = r['delta'] - b['delta']
        print(f"{label:<22} {chrom:<8} {rstr:<22} {bstr:<22} {drop:+.4f}")
        summary.append({'channel':label,'chrom':chrom,'delta_random':r['delta'],
                       'delta_blocked':b['delta'],'CI_low_blocked':b['CI_low']})

with open(f"{OUT_DIR}/probing_v3_rigorous_results.json", 'w') as f:
    json.dump({'pre_reg_hash':PRE_REG_HASH,'all':all_results,'summary':summary}, f, indent=2)

# Decision
print(f"\n{'='*70}\nDECISION\n{'='*70}")
hl11 = [s for s in summary if s['channel']=='hidden_norm_L11']
if hl11:
    mean_d = np.mean([s['delta_blocked'] for s in hl11])
    all_pos = all(s['CI_low_blocked'] > 0 for s in hl11)
    print(f"hidden_norm[L11] mean ΔAUC blocked: {mean_d:+.4f}")
    print(f"All chrom CI95 lower bounds > 0:    {all_pos}")
    if mean_d > 0.02 and all_pos:
        print(f"\n  ✓ V5 captures cCRE info beyond k-mer baseline (rigorous)")
    elif mean_d > 0.005:
        print(f"\n  ~ V5 effect modest but consistent")
    else:
        print(f"\n  ✗ V5 effect collapses under rigorous evaluation")
