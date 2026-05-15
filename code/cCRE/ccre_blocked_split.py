#!/usr/bin/env python3
"""EXP-8: cCRE blocked-genomic split — fast vectorized version."""
import os, sys, gc, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score, average_precision_score

# CRITICAL: line-buffered stdout so we see progress
sys.stdout.reconfigure(line_buffering=True)

HIDDEN_DIR = Path('/root/autodl-tmp/hidden_640d')
CCRE_BED = Path('/root/autodl-fs/atlas/GRCh38-cCREs.bed')
OUT = Path('/root/autodl-tmp/boltz_rerun/ccre_blocked')
OUT.mkdir(parents=True, exist_ok=True)

BIN_SIZE = 200
N_BINS = 668987

def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)

def load_hidden_concat():
    log('Loading hidden states...')
    feats = []
    for L in [3, 6, 11]:
        p = HIDDEN_DIR / f'chr10_L{L}_hidden_640d.npy'
        a = np.load(p, mmap_mode='r')
        log(f'  L{L}: shape {a.shape}, dtype {a.dtype}')
        # Convert to float32 — must materialize from mmap
        feats.append(np.asarray(a, dtype=np.float32))
    X = np.concatenate(feats, axis=1)
    log(f'  Combined X: shape {X.shape}, dtype {X.dtype}, '
        f'{X.nbytes/1e9:.2f} GB')
    return X

def load_ccre_labels(n_bins):
    """Vectorized: read all chr10 cCRE intervals, then mark bins overlapping any."""
    log(f'Loading cCRE labels for {n_bins} chr10 bins...')
    starts, ends = [], []
    with open(CCRE_BED) as f:
        for line in f:
            parts = line.split('\t')
            if parts[0] not in ('chr10', '10'): continue
            starts.append(int(parts[1]))
            ends.append(int(parts[2]))
    log(f'  Found {len(starts)} chr10 cCREs')

    if len(starts) == 0:
        log('[FATAL] zero chr10 cCREs found, check BED file')
        return None
    
    # VECTORIZED bin labelling:
    # For each cCRE [s, e), mark bins floor(s/200) .. ceil(e/200)
    starts_arr = np.array(starts)
    ends_arr = np.array(ends)
    bin_start_idx = (starts_arr // BIN_SIZE).clip(0, n_bins-1)
    bin_end_idx = ((ends_arr - 1) // BIN_SIZE).clip(0, n_bins-1)
    
    y = np.zeros(n_bins, dtype=np.int8)
    for bs, be in zip(bin_start_idx, bin_end_idx):
        y[bs:be+1] = 1
    
    log(f'  Total cCRE+ bins: {y.sum()} ({y.mean()*100:.2f}%)')
    return y

def cv_aucs(X, y, splits, name):
    """Run probe with given splits, return AUC/AP arrays."""
    aucs, aps = [], []
    log(f'  {name}: running {len(splits)} folds...')
    for fold, (tr, te) in enumerate(splits):
        n_pos_tr = y[tr].sum()
        n_pos_te = y[te].sum()
        if n_pos_tr < 100 or n_pos_te < 100:
            log(f'    fold {fold}: too few positives (tr={n_pos_tr}, te={n_pos_te}), skip')
            continue
        t0 = time.time()
        # Subsample training for speed (sklearn LR with 600k samples is slow)
        # Take all positives + 5x negatives
        if len(tr) > 50000:
            rng = np.random.RandomState(42 + fold)
            tr_pos = tr[y[tr] == 1]
            tr_neg = tr[y[tr] == 0]
            n_neg_keep = min(len(tr_neg), len(tr_pos) * 5)
            tr_neg_sample = rng.choice(tr_neg, n_neg_keep, replace=False)
            tr_use = np.concatenate([tr_pos, tr_neg_sample])
        else:
            tr_use = tr
        scl = StandardScaler().fit(X[tr_use])
        Xt = scl.transform(X[tr_use])
        Xv = scl.transform(X[te])
        clf = LogisticRegression(C=1.0, max_iter=500, solver='lbfgs', n_jobs=-1).fit(Xt, y[tr_use])
        s = clf.predict_proba(Xv)[:, 1]
        auc = roc_auc_score(y[te], s)
        ap = average_precision_score(y[te], s)
        aucs.append(auc); aps.append(ap)
        dt = time.time() - t0
        log(f'    fold {fold}: tr={len(tr_use)} (pos={(y[tr_use]==1).sum()}), '
            f'te={len(te)} (pos={n_pos_te}), AUC={auc:.4f}, AP={ap:.4f} ({dt:.0f}s)')
    return np.array(aucs), np.array(aps)

def random_5fold(n_bins):
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    return list(kf.split(np.arange(n_bins)))

def blocked_split(n_bins, block_bp=1_000_000, n_folds=5, seed=42):
    bins_per_block = block_bp // BIN_SIZE
    n_blocks = (n_bins + bins_per_block - 1) // bins_per_block
    rng = np.random.RandomState(seed)
    block_perm = rng.permutation(n_blocks)
    fold_size = n_blocks // n_folds
    bin_idx = np.arange(n_bins)
    block_id = bin_idx // bins_per_block
    splits = []
    for fold in range(n_folds):
        test_blocks = block_perm[fold*fold_size:(fold+1)*fold_size]
        is_test = np.isin(block_id, test_blocks)
        splits.append((np.where(~is_test)[0], np.where(is_test)[0]))
    return splits

def distance_separated_split(n_bins, gap_bp=100_000, n_folds=5, seed=42):
    splits_b = blocked_split(n_bins, 1_000_000, n_folds, seed)
    gap_bins = gap_bp // BIN_SIZE
    out = []
    for tr, te in splits_b:
        is_test = np.zeros(n_bins, dtype=bool)
        is_test[te] = True
        # Simple dilation: mark bins within gap_bins of any test bin
        from scipy.ndimage import binary_dilation
        buffer = binary_dilation(is_test, iterations=gap_bins)
        is_train = ~buffer
        out.append((np.where(is_train)[0], te))
    return out

def main():
    log('='*60)
    log('EXP-8: cCRE blocked-genomic split (vectorized)')
    log('='*60)
    
    if not CCRE_BED.exists():
        log(f'[FATAL] missing {CCRE_BED}'); return

    X = load_hidden_concat()
    y = load_ccre_labels(X.shape[0])
    if y is None or y.sum() < 1000:
        log('[FATAL] cCRE label loading failed'); return

    log('\n--- (1) Random 5-fold ---')
    auc_r, ap_r = cv_aucs(X, y, random_5fold(X.shape[0]), 'random')
    log(f'  Random:    AUC = {auc_r.mean():.4f} ± {auc_r.std():.4f},  AP = {ap_r.mean():.4f}')

    log('\n--- (2) Blocked 1-Mb genomic ---')
    auc_b, ap_b = cv_aucs(X, y, blocked_split(X.shape[0]), 'blocked')
    log(f'  Blocked:   AUC = {auc_b.mean():.4f} ± {auc_b.std():.4f},  AP = {ap_b.mean():.4f}')

    log('\n--- (3) Distance-separated 100kb buffer ---')
    auc_d, ap_d = cv_aucs(X, y, distance_separated_split(X.shape[0]), 'distance')
    log(f'  Distance:  AUC = {auc_d.mean():.4f} ± {auc_d.std():.4f},  AP = {ap_d.mean():.4f}')

    leakage = auc_r.mean() - auc_b.mean()
    log(f'\nAUC drop random→blocked: {leakage:+.4f}')
    if leakage < 0.01:
        verdict = 'NO leakage; random split was clean'
    elif leakage < 0.03:
        verdict = 'MILD leakage; report blocked split as primary'
    elif leakage < 0.06:
        verdict = 'MODERATE leakage; revise paper to use blocked split AUC'
    else:
        verdict = 'SEVERE leakage; rewrite cCRE section'
    log(f'Verdict: {verdict}')

    df = pd.DataFrame([
        {'split':'random_5fold', 'auc_mean':auc_r.mean(), 'auc_std':auc_r.std(),
         'ap_mean':ap_r.mean(), 'ap_std':ap_r.std()},
        {'split':'blocked_1Mb', 'auc_mean':auc_b.mean(), 'auc_std':auc_b.std(),
         'ap_mean':ap_b.mean(), 'ap_std':ap_b.std()},
        {'split':'distance_100kb', 'auc_mean':auc_d.mean(), 'auc_std':auc_d.std(),
         'ap_mean':ap_d.mean(), 'ap_std':ap_d.std()},
    ])
    df.to_csv(OUT/'ccre_blocked_split_results.tsv', sep='\t', index=False)
    with open(OUT/'verdict.txt', 'w') as f:
        f.write(f'AUC drop: {leakage:+.4f}\n{verdict}\n\n{df.to_string()}\n')
    log(f'\nWrote: {OUT}/')

if __name__ == '__main__':
    main()
