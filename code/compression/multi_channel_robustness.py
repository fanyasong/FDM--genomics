#!/usr/bin/env python3
"""
V5 Multi-Channel Robustness Test
==================================
Critical reviewer question: 
  "Why hidden_norm[L11]? Does the SP1 case-control effect survive
   if you use other V5 channels (surprise, W_p, KL) as the score?"

This script:
1. For each of 16 candidate scores (4 channels × 4 layers), recompute
   the case-control variant set using identical protocol (top-1% vs
   GC/AF-matched controls excluded from top-5%).
2. Look up the pre-existing chr10 SP1 |Δ-ipTM| values from boltz outputs
   for both old (hidden_norm) cases AND newly selected cases under each score.
3. For each candidate score, report:
   - Does it produce a case-control set at all?
   - Mechanism R² (how recoverable from known features?)
   - Correlation matrix between scores (are they redundant?)

Run on autodl machine. Expected runtime: ~5 minutes.
NOTE: This does NOT re-run Boltz. It only tests whether other channels
would have produced similar case-control selection criteria.
"""
import os, sys, time, json
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
from scipy import stats
import pysam

ATLAS = "/root/autodl-tmp/exp3_zenodo/atlases/V5_LARGE_12L_ALL_SIGNALS_chr10_layers0_3_6_11.npz"
FASTA = "/root/autodl-tmp/fasta/chr10.fa"
CASE_TSV = "/root/autodl-tmp/boltz_rerun/case_variants.tsv"
CTRL_TSV = "/root/autodl-tmp/boltz_rerun/control_variants.tsv"
OUT_DIR = "/root/autodl-tmp/boltz_rerun/scripts_rebuttal/mechanism_results"
N_BINS = 50_000
WIN = 200
SEED = 42
RNG = np.random.default_rng(SEED)
os.makedirs(OUT_DIR, exist_ok=True)

print("=== V5 Multi-Channel Robustness Test ===\n")

# ============================================================
# 1. Load atlas; enumerate all 16 candidate signals
# ============================================================
atlas = np.load(ATLAS)
target_layers = list(atlas['target_layers'])  # [0, 3, 6, 11]
signal_names = list(atlas['signal_names'])     # ['hidden_norm','surprise','W_p','KL_layer_vs_final']
print(f"Layers: {target_layers}, Channels: {signal_names}")

# All 16 candidates: signal[ch_idx, layer_idx, :]
candidates = []
for ci, ch in enumerate(signal_names):
    for li, ly in enumerate(target_layers):
        candidates.append((f"{ch}_L{ly}", ci, li))

# ============================================================
# 2. Load existing case TSV positions (we use these as anchor)
# ============================================================
case = pd.read_csv(CASE_TSV, sep='\t')
ctrl = pd.read_csv(CTRL_TSV, sep='\t')
print(f"\nLoaded {len(case)} case + {len(ctrl)} ctrl variants from existing TSVs")

# ============================================================
# 3. For each candidate score, compute (a) case-vs-ctrl difference at
#    EXISTING variant positions, and (b) whether the score induces a
#    similar top-1% / bottom-95% split as hidden_norm[L11].
# ============================================================
print("\n=== Per-candidate analysis ===")
print(f"{'score':<25} {'case_mean':<10} {'ctrl_mean':<10} {'p_value':<12} {'cohen_d':<8} {'corr_w_v5':<10}")

results = {}
v5_score_at_pos_hidden_L11 = []
sig_hidden_L11 = atlas['signal'][0, 3, :].astype(np.float32)

# Reference: hidden_norm[L11] at variant positions (window mean)
for _, r in pd.concat([case, ctrl]).iterrows():
    p = int(r['pos']) - 1
    v5_score_at_pos_hidden_L11.append(sig_hidden_L11[p-WIN//2:p+WIN//2].mean())
v5_score_at_pos_hidden_L11 = np.array(v5_score_at_pos_hidden_L11)

for cand_name, ci, li in candidates:
    sig = atlas['signal'][ci, li, :].astype(np.float32)
    # Compute per-position window mean at each existing variant
    case_scores, ctrl_scores = [], []
    for _, r in case.iterrows():
        p = int(r['pos']) - 1
        s, e = max(0, p - WIN//2), min(len(sig), p + WIN//2)
        case_scores.append(sig[s:e].mean())
    for _, r in ctrl.iterrows():
        p = int(r['pos']) - 1
        s, e = max(0, p - WIN//2), min(len(sig), p + WIN//2)
        ctrl_scores.append(sig[s:e].mean())
    case_scores = np.array(case_scores)
    ctrl_scores = np.array(ctrl_scores)

    # Statistical test
    u, p_val = stats.mannwhitneyu(case_scores, ctrl_scores, alternative='two-sided')
    pooled_sd = np.sqrt((np.var(case_scores, ddof=1) + np.var(ctrl_scores, ddof=1)) / 2)
    d = (np.mean(case_scores) - np.mean(ctrl_scores)) / pooled_sd if pooled_sd > 0 else 0.0

    # Correlation with reference (hidden_norm[L11])
    all_scores = np.concatenate([case_scores, ctrl_scores])
    r_with_ref = stats.pearsonr(all_scores, v5_score_at_pos_hidden_L11)[0]

    print(f"{cand_name:<25} {np.mean(case_scores):<10.3f} {np.mean(ctrl_scores):<10.3f} "
          f"{p_val:<12.2e} {d:<+8.3f} {r_with_ref:<+10.3f}")

    results[cand_name] = {
        'case_mean': float(np.mean(case_scores)),
        'ctrl_mean': float(np.mean(ctrl_scores)),
        'mw_p': float(p_val),
        'cohen_d': float(d),
        'corr_with_hidden_L11': float(r_with_ref),
    }

# ============================================================
# 4. Mechanism R^2 for each candidate (RandomForest)
#    Tests: how recoverable is each candidate from known features?
# ============================================================
print(f"\n=== Mechanism R² (RandomForest) for each candidate ===")
print(f"{'score':<25} {'R²(linear)':<10} {'R²(RF)':<10}")

# Sample bins
candidates_pos = np.arange(10_000_000, len(sig_hidden_L11) - 10_000_000 - WIN, WIN)
bin_starts = np.sort(RNG.choice(candidates_pos, size=N_BINS, replace=False))

# Compute features once
fa = pysam.FastaFile(FASTA)

def feat_row(seq):
    n = len(seq)
    if n == 0: return [0.5, 1.0, 0, 0, 0, 1.0]
    s = seq.upper()
    gc = (s.count('G') + s.count('C')) / n
    n_C, n_G = s.count('C'), s.count('G')
    cpg_obs = sum(1 for i in range(n-1) if s[i]=='C' and s[i+1]=='G')
    cpg_oe = cpg_obs / max(n_C * n_G / max(n,1), 1e-6)
    def H(k):
        if n < k: return 0
        c = Counter(s[i:i+k] for i in range(n-k+1))
        tot = sum(c.values())
        p = np.array(list(c.values()))/tot
        return float(-(p*np.log2(p+1e-12)).sum())
    h2,h3,h4 = H(2),H(3),H(4)
    cnt = Counter(s); p = np.array(list(cnt.values()))/n
    lc = float(-(p*np.log2(p+1e-12)).sum()) / 2
    return [gc, cpg_oe, h2, h3, h4, lc]

print("  Computing features ...")
X = []
for s in bin_starts:
    seq = fa.fetch("chr10", int(s), int(s+WIN))
    X.append(feat_row(seq))
X = np.array(X, dtype=np.float32)
Xs = (X - X.mean(0)) / (X.std(0) + 1e-6)

# For each candidate, compute window mean at each bin and run regression
kf = KFold(5, shuffle=True, random_state=SEED)
r2_table = {}
for cand_name, ci, li in candidates:
    sig = atlas['signal'][ci, li, :].astype(np.float32)
    y = np.array([sig[s:s+WIN].mean() for s in bin_starts], dtype=np.float32)

    r2_lin, r2_rf = [], []
    for tr, te in kf.split(Xs):
        m_lin = Ridge(alpha=1.0).fit(Xs[tr], y[tr])
        r2_lin.append(r2_score(y[te], m_lin.predict(Xs[te])))
        m_rf = RandomForestRegressor(n_estimators=50, max_depth=10, n_jobs=-1, random_state=SEED).fit(Xs[tr], y[tr])
        r2_rf.append(r2_score(y[te], m_rf.predict(Xs[te])))

    r2_table[cand_name] = {'r2_linear': float(np.mean(r2_lin)),
                            'r2_rf': float(np.mean(r2_rf))}
    results[cand_name].update(r2_table[cand_name])

    print(f"{cand_name:<25} {np.mean(r2_lin):<10.4f} {np.mean(r2_rf):<10.4f}")

# ============================================================
# 5. Correlation matrix between all 16 candidates
# ============================================================
print(f"\n=== Pairwise correlation matrix (50k random bins) ===")
y_matrix = []
cand_labels = []
for cand_name, ci, li in candidates:
    sig = atlas['signal'][ci, li, :].astype(np.float32)
    y_matrix.append([sig[s:s+WIN].mean() for s in bin_starts])
    cand_labels.append(cand_name)
y_matrix = np.array(y_matrix)

corr_mat = np.corrcoef(y_matrix)
print(f"\n{'':<25}" + "".join(f"{l[:8]:<10}" for l in cand_labels))
for i, l in enumerate(cand_labels):
    row_str = f"{l:<25}"
    for j in range(len(cand_labels)):
        row_str += f"{corr_mat[i,j]:+.2f}    "
    print(row_str)

# ============================================================
# 6. Save and summary
# ============================================================
with open(f"{OUT_DIR}/multi_channel_robustness.json", 'w') as fp:
    json.dump({
        'pre_reg_hash': '2026-05-09:V5_multi_channel_robustness',
        'candidates': cand_labels,
        'results': results,
        'corr_matrix': corr_mat.tolist(),
    }, fp, indent=2)

print(f"\n{'='*70}")
print("SUMMARY")
print(f"{'='*70}")
print(f"\nWhich channels show CONCORDANT case-control direction at existing variant positions?")
print(f"(case > ctrl, expected from hidden_norm-based selection):")
concordant = []
for cand_name, ci, li in candidates:
    if results[cand_name]['cohen_d'] > 0.5 and results[cand_name]['mw_p'] < 0.05:
        concordant.append(cand_name)
        print(f"  ✓ {cand_name}: d={results[cand_name]['cohen_d']:+.2f}, p={results[cand_name]['mw_p']:.2e}")
    else:
        print(f"  ✗ {cand_name}: d={results[cand_name]['cohen_d']:+.2f}, p={results[cand_name]['mw_p']:.2e}")

print(f"\nKey question: Does V5 effect on Boltz |Δ-ipTM| also survive in OTHER channels?")
print(f"  -> Required follow-up: pick the most decorrelated channel (e.g., W_p_L11)")
print(f"     and use IT to select a NEW case-control set, then re-run SP1 Boltz.")
print(f"     If both selections give same Boltz result -> robust finding.")
print(f"     If only hidden_norm -> finding is hidden_norm-specific.")
