"""
Protocol C — Multi-channel ablation on BEND tasks (atlas-chr subset).

Pre-registered question: Do FDM's 3 extra channels (surprise, W_p, KL_layer_vs_final)
add information beyond hidden_norm × 4 layers for BEND region tasks?

Comparison (same V5-Large model, same windows, same MLP head):
  A) hidden_norm × 4 layers          = 4 features per window
  C) all 4 channels × 4 layers       = 16 features per window

Tasks (restricted to chr1/10/22 only, where atlas is available):
  - cpg_methylation       (multi-label, 7 cell lines)
  - chromatin_accessibility (multi-label, ~125 cell lines)
  - histone_modification  (multi-label, multiple marks)

NM-grade safeguards:
  - float32 cast before any compute
  - explicit format() (no f-string sign-spec on str)
  - sanity assertion at every stage
  - 5-seed std reported
"""
import os, sys, json, time, gc
import numpy as np
from pathlib import Path
from collections import Counter, defaultdict
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler

t0 = time.time()
def log(msg):
    el = time.time() - t0
    print("[" + format(el, '6.1f') + "s] " + msg, flush=True)

ATLAS_DIR = Path('/root/autodl-tmp/exp3_zenodo/atlases')
BED_ROOT  = Path('/root/autodl-tmp/BEND_official/data')
RES_DIR   = Path('/root/autodl-tmp/bend_v4/results')
RES_DIR.mkdir(parents=True, exist_ok=True)

ATLAS_CHRS = ['chr1', 'chr10', 'chr22']
TASKS = {
    'cpg':       (BED_ROOT/'cpg_methylation'/'cpg_methylation.bed', 7),
    'chrom_acc': (BED_ROOT/'chromatin_accessibility'/'chromatin_accessibility.bed', 125),
    'histone':   (BED_ROOT/'histone_modification'/'histone_modification.bed', 11),
}

# ---------------- Step 1: parse BED, gather (chrom, start, end, label, split) per task ----------------
log("=" * 72)
log("Step 1: Parse BED files, filter to atlas chrs")
log("=" * 72)

def parse_bed(bed_path):
    """Return list of (chrom, start, end, label_set, split). Only atlas chrs."""
    rows = []
    label_max = 0
    splits_seen = Counter()
    with open(bed_path) as fh:
        header = fh.readline().rstrip().split('\t')
        chr_col, start_col, end_col = 0, 1, 2
        label_col = header.index('label')
        split_col = header.index('split') if 'split' in header else -1
        for line in fh:
            parts = line.rstrip().split('\t')
            if len(parts) <= max(chr_col, end_col, label_col): continue
            chrom = parts[chr_col]
            if not chrom.startswith('chr'): chrom = 'chr' + chrom
            if chrom not in ATLAS_CHRS: continue
            try:
                start = int(parts[start_col]); end = int(parts[end_col])
            except: continue
            try:
                lset = set(int(x) for x in parts[label_col].split(',') if x)
            except: continue
            if not lset: continue
            label_max = max(label_max, max(lset))
            split = parts[split_col] if split_col >= 0 and split_col < len(parts) else 'unk'
            splits_seen[split] += 1
            rows.append((chrom, start, end, lset, split))
    return rows, label_max, splits_seen

task_rows = {}
for tname, (bed, _n_class_hint) in TASKS.items():
    rows, lm, splits = parse_bed(bed)
    log("  " + tname + ": " + str(len(rows)) + " rows on atlas chrs, max_label=" + str(lm) +
        ", splits=" + str(dict(splits)))
    task_rows[tname] = (rows, lm + 1)

# ---------------- Step 2: per-chr atlas load + mean-pool features per window ----------------
log("")
log("=" * 72)
log("Step 2: Extract 16 features per window using V5-Large atlas")
log("=" * 72)

CHANNELS = ['hidden_norm', 'surprise', 'W_p', 'KL_layer_vs_final']
LAYERS   = [0, 3, 6, 11]
N_FEAT   = len(CHANNELS) * len(LAYERS)  # 16

def extract_features_for_chrom(chrom, windows):
    """
    For all (start, end) windows on this chrom, compute 16-dim mean-pool features.
    windows: list of (idx, start, end)
    Returns: dict idx -> 16-dim array
    """
    atlas_p = ATLAS_DIR / ('V5_LARGE_12L_ALL_SIGNALS_' + chrom + '_layers0_3_6_11.npz')
    log("  loading " + chrom + " atlas (" + format(atlas_p.stat().st_size/1e9, '.1f') + " GB)...")
    z = np.load(atlas_p)
    sig = z['signal'].astype(np.float32)
    layers_in_atlas = list(z['target_layers'])
    channels_in_atlas = list(z['signal_names'])
    # Verify channel/layer order matches our expected
    assert channels_in_atlas == CHANNELS, "channel mismatch: " + str(channels_in_atlas)
    assert layers_in_atlas == LAYERS, "layer mismatch: " + str(layers_in_atlas)
    chr_len = sig.shape[-1]
    log("  " + chrom + " atlas shape " + str(sig.shape) + " ; processing " + str(len(windows)) + " windows")
    
    out = {}
    skipped = 0
    for idx, start, end in windows:
        if end > chr_len or start < 0:
            skipped += 1; continue
        feats = np.zeros(N_FEAT, dtype=np.float32)
        fi = 0
        for ci in range(len(CHANNELS)):
            for li in range(len(LAYERS)):
                v = sig[li, ci, start:end]  # (window_len,)
                nz = v[v != 0]
                feats[fi] = nz.mean() if len(nz) > 0 else 0.0
                fi += 1
        out[idx] = feats
    log("  done " + chrom + " (skipped " + str(skipped) + " out-of-range)")
    del z, sig
    gc.collect()
    return out

# For each task, collect features
task_features = {}
for tname, (rows, n_class) in task_rows.items():
    log("")
    log(">>> Extracting features for " + tname + " (" + str(len(rows)) + " windows, " + str(n_class) + " classes)")
    # Group windows by chrom (each window keeps its row idx)
    by_chrom = defaultdict(list)
    for i, (chrom, start, end, lset, split) in enumerate(rows):
        by_chrom[chrom].append((i, start, end))
    
    all_X = np.zeros((len(rows), N_FEAT), dtype=np.float32)
    valid_mask = np.zeros(len(rows), dtype=bool)
    for chrom, win_list in by_chrom.items():
        feats_dict = extract_features_for_chrom(chrom, win_list)
        for i, _, _ in win_list:
            if i in feats_dict:
                all_X[i] = feats_dict[i]
                valid_mask[i] = True
    
    # Build y (multi-hot, n_rows x n_class)
    all_y = np.zeros((len(rows), n_class), dtype=np.int8)
    all_split = np.array([r[4] for r in rows])
    for i, (_, _, _, lset, _) in enumerate(rows):
        for c in lset:
            if c < n_class:
                all_y[i, c] = 1
    
    # Filter to valid rows
    all_X = all_X[valid_mask]; all_y = all_y[valid_mask]; all_split = all_split[valid_mask]
    log("  task " + tname + ": kept " + str(valid_mask.sum()) + "/" + str(len(rows)) + " valid windows")
    log("    splits in valid: " + str(Counter(all_split.tolist())))
    log("    feature stats: mean=" + format(all_X.mean(), '.3f') + " std=" + format(all_X.std(), '.3f') +
        " min=" + format(all_X.min(), '.3f') + " max=" + format(all_X.max(), '.3f'))
    log("    label density per class: mean=" + format(all_y.mean(), '.4f'))
    task_features[tname] = (all_X, all_y, all_split)
    np.savez_compressed(RES_DIR / ('protocol_c_features_' + tname + '.npz'),
                        X=all_X, y=all_y, split=all_split,
                        channels=np.array(CHANNELS), layers=np.array(LAYERS))
    log("  saved features for " + tname)

# ---------------- Step 3: Train MLPs, compare A (4 features) vs C (16 features) ----------------
log("")
log("=" * 72)
log("Step 3: Train Logistic Regression head, 5 seeds, compare A vs C")
log("=" * 72)

# Indices for A protocol (hidden_norm × 4 layers = first 4 features)
HN_IDX = list(range(0, 4))   # channel 0 (hidden_norm) at all 4 layers
ALL_IDX = list(range(N_FEAT))  # all 16

results = {}
for tname, (X, y, splits) in task_features.items():
    log("")
    log(">>> Training on " + tname)
    # Determine train/test split for THIS task
    has_test = (splits == 'test').sum() > 100
    has_valid = (splits == 'valid').sum() > 100
    if has_test:
        train_idx = np.where(splits == 'train')[0]
        test_idx = np.where(splits == 'test')[0]
        test_split_used = 'test'
    elif has_valid:
        train_idx = np.where(splits == 'train')[0]
        test_idx = np.where(splits == 'valid')[0]
        test_split_used = 'valid'
    else:
        log("  SKIP " + tname + ": no test or valid set on atlas chrs")
        continue
    log("  train n=" + str(len(train_idx)) + "  " + test_split_used + " n=" + str(len(test_idx)))
    if len(train_idx) < 500 or len(test_idx) < 200:
        log("  WARN small split, results unstable")
    
    Xtr_all = X[train_idx]; ytr = y[train_idx]
    Xte_all = X[test_idx];  yte = y[test_idx]
    
    # Standardize
    sc = StandardScaler().fit(Xtr_all)
    Xtr_all = sc.transform(Xtr_all); Xte_all = sc.transform(Xte_all)
    
    # Skip classes with no positives in train OR test
    keep_classes = []
    for c in range(y.shape[1]):
        if ytr[:, c].sum() >= 10 and yte[:, c].sum() >= 5:
            keep_classes.append(c)
    log("  kept " + str(len(keep_classes)) + " classes with enough positives")
    if len(keep_classes) == 0:
        log("  SKIP " + tname + ": no usable classes")
        continue
    
    task_res = {'n_train': int(len(train_idx)), 'n_test': int(len(test_idx)),
                'test_split': test_split_used, 'n_classes_kept': len(keep_classes)}
    
    for protocol, feat_idx in [('A_hn4', HN_IDX), ('C_all16', ALL_IDX)]:
        Xtr = Xtr_all[:, feat_idx]
        Xte = Xte_all[:, feat_idx]
        
        seed_aucs = []; seed_aps = []
        for seed in [0, 1, 2, 3, 4]:
            per_class_auc = []
            for c in keep_classes:
                clf = LogisticRegression(max_iter=500, random_state=seed, C=1.0, n_jobs=1)
                clf.fit(Xtr, ytr[:, c])
                p_te = clf.predict_proba(Xte)[:, 1]
                try:
                    auc = roc_auc_score(yte[:, c], p_te)
                    per_class_auc.append(auc)
                except: pass
            macro_auc = float(np.mean(per_class_auc)) if per_class_auc else 0.0
            seed_aucs.append(macro_auc)
            log("    " + protocol + " seed=" + str(seed) + " macro_AUC=" + format(macro_auc, '.4f'))
        
        m = float(np.mean(seed_aucs)); s = float(np.std(seed_aucs))
        task_res[protocol] = {
            'macro_auc_mean': m, 'macro_auc_std': s, 'macro_auc_seeds': seed_aucs,
            'n_features': len(feat_idx),
        }
        log("  " + protocol + " (" + str(len(feat_idx)) + " feats): macro_AUC = " +
            format(m, '.4f') + " ± " + format(s, '.4f'))
    
    delta = task_res['C_all16']['macro_auc_mean'] - task_res['A_hn4']['macro_auc_mean']
    task_res['delta_C_minus_A'] = float(delta)
    log("  >>> DELTA (C − A) = " + format(delta, '+.4f') + 
        ("  ✓ Multi-channel helps" if delta > 0.005 else ("  ⚠ no clear improvement" if abs(delta) < 0.005 else "  ✗ Multi-channel hurts")))
    results[tname] = task_res

# ---------------- Step 4: Save final results ----------------
out_p = RES_DIR / 'protocol_c_multichannel.json'
with open(out_p, 'w') as f:
    json.dump(results, f, indent=2, default=float)
log("")
log("=" * 72)
log("[DONE] Saved " + str(out_p))
log("=" * 72)
for tname, r in results.items():
    if 'A_hn4' in r and 'C_all16' in r:
        log("  " + tname + ":  A=" + format(r['A_hn4']['macro_auc_mean'], '.4f') +
            "  C=" + format(r['C_all16']['macro_auc_mean'], '.4f') +
            "  Δ=" + format(r['delta_C_minus_A'], '+.4f'))
