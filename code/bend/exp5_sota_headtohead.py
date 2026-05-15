#!/usr/bin/env python3
"""
Experiment 5: Head-to-head FDM vs gLM SOTA on identical chr1+chr10 cCRE bins.

Compares:
  - V5-Large (ours)
  - Nucleotide Transformer 500M
  - DNABERT-2
  - HyenaDNA medium
  - Random init V5-Large (control)
  - GC content (basic baseline)

All on SAME chr1+chr10 bins, SAME cCRE labels, SAME 5-fold + strict OOD protocol.

USAGE:
    python3 exp5_sota_headtohead.py
"""
import sys, os, gzip
sys.path.insert(0, '/root/autodl-fs/FDM-v2/code/FDM-v2')
sys.path = [p for p in sys.path if 'fdm_clean' not in p]

import torch, numpy as np, gc
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold

OUT_DIR = '/root/autodl-tmp/exp5_sota'
os.makedirs(OUT_DIR, exist_ok=True)

GENOME = '/root/autodl-fs/FDM-v2/data/hg38_v2'
CCRE = '/autodl-fs/data/GRCh38-cCREs.bed'
BIN = 200

def load_yv(chrom):
    fp = f'{GENOME}/{chrom}.fa.gz'
    parts = []
    with gzip.open(fp, 'rt') as f:
        for line in f:
            if not line.startswith('>'): parts.append(line.strip().upper())
    seq = ''.join(parts); L = len(seq); nb = L // BIN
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
    return seq, y, valid

def evaluate_model(model_name, X_chr1, X_chr10, y1, v1, y10, v10):
    """Strict OOD + within-CV evaluation."""
    print(f"\n--- {model_name} ---")
    
    # Strict chr10 → chr1
    Xt = X_chr10[v10]; yt = y10[v10]
    Xe = X_chr1[v1]; ye = y1[v1]
    if len(Xt) > 200000:
        np.random.seed(42)
        idx = np.random.choice(len(Xt), 200000, replace=False)
        Xt, yt = Xt[idx], yt[idx]
    clf = Pipeline([('s', StandardScaler()), ('lr', LogisticRegression(C=1.0, max_iter=5000))])
    clf.fit(Xt, yt)
    pred = clf.predict_proba(Xe)[:, 1]
    auc_strict_10_1 = roc_auc_score(ye, pred)
    
    # Strict chr1 → chr10
    Xt = X_chr1[v1]; yt = y1[v1]
    Xe = X_chr10[v10]; ye = y10[v10]
    if len(Xt) > 200000:
        idx = np.random.choice(len(Xt), 200000, replace=False)
        Xt, yt = Xt[idx], yt[idx]
    clf = Pipeline([('s', StandardScaler()), ('lr', LogisticRegression(C=1.0, max_iter=5000))])
    clf.fit(Xt, yt)
    pred = clf.predict_proba(Xe)[:, 1]
    auc_strict_1_10 = roc_auc_score(ye, pred)
    
    # Within-chrom 5-fold (chr10)
    Xv = X_chr10[v10]; yv = y10[v10]
    if len(Xv) > 200000:
        idx = np.random.choice(len(Xv), 200000, replace=False)
        Xv, yv = Xv[idx], yv[idx]
    kf = KFold(5, shuffle=True, random_state=42)
    aucs = []
    for tr, te in kf.split(Xv):
        clf = Pipeline([('s', StandardScaler()), ('lr', LogisticRegression(C=1.0, max_iter=5000))])
        clf.fit(Xv[tr], yv[tr])
        pred = clf.predict_proba(Xv[te])[:, 1]
        aucs.append(roc_auc_score(yv[te], pred))
    auc_cv = np.mean(aucs)
    auc_cv_std = np.std(aucs)
    
    print(f"  Strict chr10→chr1: AUC = {auc_strict_10_1:.4f}")
    print(f"  Strict chr1→chr10: AUC = {auc_strict_1_10:.4f}")
    print(f"  chr10 5-fold CV:   AUC = {auc_cv:.4f} ± {auc_cv_std:.4f}")
    
    return {
        'model': model_name,
        'strict_chr10_to_chr1': auc_strict_10_1,
        'strict_chr1_to_chr10': auc_strict_1_10,
        'within_chr10_cv': auc_cv,
        'within_chr10_cv_std': auc_cv_std,
        'embedding_dim': X_chr1.shape[1]
    }

# ============================================================================
# Setup: load labels + genome
# ============================================================================
print("Loading chr1, chr10 labels and sequences...")
seq1, y1, v1 = load_yv('chr1')
seq10, y10, v10 = load_yv('chr10')
nb1 = len(seq1) // BIN
nb10 = len(seq10) // BIN
print(f"chr1: {nb1} bins, valid={v1.sum()}, cCRE={(y1 & v1).sum()}")
print(f"chr10: {nb10} bins, valid={v10.sum()}, cCRE={(y10 & v10).sum()}")

results = []

# ============================================================================
# Baseline 1: GC content
# ============================================================================
print("\n" + "="*70)
print("Computing GC content baseline...")
gc1 = np.array([(seq1[i*BIN:(i+1)*BIN].count('G') + seq1[i*BIN:(i+1)*BIN].count('C')) / BIN
                for i in range(nb1)]).reshape(-1, 1).astype(np.float32)
gc10 = np.array([(seq10[i*BIN:(i+1)*BIN].count('G') + seq10[i*BIN:(i+1)*BIN].count('C')) / BIN
                 for i in range(nb10)]).reshape(-1, 1).astype(np.float32)
results.append(evaluate_model('GC content (1-d)', gc1, gc10, y1, v1, y10, v10))

# ============================================================================
# V5-Large (ours, already extracted)
# ============================================================================
print("\n" + "="*70)
print("Loading V5-Large hidden states...")
H1 = np.hstack([np.load(f'/root/autodl-tmp/chr1_L{li}_hidden_640d.npy') for li in [3,6,11]])
H10 = np.hstack([np.load(f'/root/autodl-tmp/chr10_L{li}_hidden_640d.npy') for li in [3,6,11]])
H1 = H1[:nb1]; H10 = H10[:nb10]
results.append(evaluate_model('V5-Large L3+L6+L11 (1920d)', H1, H10, y1, v1, y10, v10))
del H1, H10; gc.collect()

# ============================================================================
# Nucleotide Transformer 500M
# ============================================================================
def extract_NT(chrom_seq, nb):
    print(f"  Extracting NT-500M embeddings for {nb} bins...")
    try:
        from transformers import AutoTokenizer, AutoModel
        tok = AutoTokenizer.from_pretrained("InstaDeepAI/nucleotide-transformer-500m-human-ref",
                                             trust_remote_code=True)
        mod = AutoModel.from_pretrained("InstaDeepAI/nucleotide-transformer-500m-human-ref",
                                         trust_remote_code=True).cuda().eval()
        embs = np.zeros((nb, 1280), dtype=np.float32)
        # NT uses 6mers, max input 1000 tokens (6kb sequence)
        # We give 200bp + flanking 200bp = 600bp center 200bp
        BATCH = 16
        WIN = 600
        for i in range(0, nb, BATCH):
            batch_seqs = []
            for j in range(i, min(i+BATCH, nb)):
                start = max(0, j*BIN - 200)
                end = min(len(chrom_seq), j*BIN + 400)
                batch_seqs.append(chrom_seq[start:end])
            inputs = tok(batch_seqs, return_tensors='pt', padding=True, truncation=True, max_length=1000).to('cuda')
            with torch.no_grad():
                out = mod(**inputs, output_hidden_states=True)
            # Last hidden state, mean pool
            h = out.last_hidden_state.mean(dim=1).cpu().numpy()  # (B, 1280)
            embs[i:i+len(batch_seqs)] = h
            if i % (BATCH*100) == 0: print(f"    {i}/{nb}")
        del mod, tok; gc.collect(); torch.cuda.empty_cache()
        return embs
    except Exception as e:
        print(f"  NT-500M failed: {e}")
        print(f"  Install: pip install transformers")
        return None

print("\n" + "="*70)
print("Nucleotide Transformer 500M")
NT1 = extract_NT(seq1, nb1)
if NT1 is not None:
    NT10 = extract_NT(seq10, nb10)
    results.append(evaluate_model('NT-500M (1280d)', NT1, NT10, y1, v1, y10, v10))
    del NT1, NT10; gc.collect()

# ============================================================================
# DNABERT-2
# ============================================================================
def extract_DNABERT2(chrom_seq, nb):
    print(f"  Extracting DNABERT-2 embeddings for {nb} bins...")
    try:
        from transformers import AutoTokenizer, AutoModel
        tok = AutoTokenizer.from_pretrained("zhihan1996/DNABERT-2-117M", trust_remote_code=True)
        mod = AutoModel.from_pretrained("zhihan1996/DNABERT-2-117M", trust_remote_code=True).cuda().eval()
        embs = np.zeros((nb, 768), dtype=np.float32)
        BATCH = 32
        for i in range(0, nb, BATCH):
            batch_seqs = []
            for j in range(i, min(i+BATCH, nb)):
                start = max(0, j*BIN - 200)
                end = min(len(chrom_seq), j*BIN + 400)
                batch_seqs.append(chrom_seq[start:end])
            inputs = tok(batch_seqs, return_tensors='pt', padding=True, truncation=True).to('cuda')
            with torch.no_grad():
                h = mod(**inputs)[0]  # last_hidden_state
            embs[i:i+len(batch_seqs)] = h.mean(dim=1).cpu().numpy()
            if i % (BATCH*100) == 0: print(f"    {i}/{nb}")
        del mod, tok; gc.collect(); torch.cuda.empty_cache()
        return embs
    except Exception as e:
        print(f"  DNABERT-2 failed: {e}")
        return None

print("\n" + "="*70)
print("DNABERT-2")
DB1 = extract_DNABERT2(seq1, nb1)
if DB1 is not None:
    DB10 = extract_DNABERT2(seq10, nb10)
    results.append(evaluate_model('DNABERT-2 (768d)', DB1, DB10, y1, v1, y10, v10))
    del DB1, DB10; gc.collect()

# ============================================================================
# HyenaDNA
# ============================================================================
def extract_HyenaDNA(chrom_seq, nb):
    print(f"  Extracting HyenaDNA embeddings for {nb} bins...")
    try:
        from transformers import AutoTokenizer, AutoModel
        tok = AutoTokenizer.from_pretrained("LongSafari/hyenadna-medium-160k-seqlen-hf",
                                             trust_remote_code=True)
        mod = AutoModel.from_pretrained("LongSafari/hyenadna-medium-160k-seqlen-hf",
                                         trust_remote_code=True).cuda().eval()
        embs = np.zeros((nb, 256), dtype=np.float32)
        BATCH = 8
        for i in range(0, nb, BATCH):
            batch_seqs = []
            for j in range(i, min(i+BATCH, nb)):
                start = max(0, j*BIN - 1000)  # HyenaDNA likes longer context
                end = min(len(chrom_seq), j*BIN + 1200)
                batch_seqs.append(chrom_seq[start:end])
            inputs = tok(batch_seqs, return_tensors='pt', padding=True, truncation=True).to('cuda')
            with torch.no_grad():
                h = mod(**inputs).last_hidden_state
            embs[i:i+len(batch_seqs)] = h.mean(dim=1).cpu().numpy()
            if i % (BATCH*200) == 0: print(f"    {i}/{nb}")
        del mod, tok; gc.collect(); torch.cuda.empty_cache()
        return embs
    except Exception as e:
        print(f"  HyenaDNA failed: {e}")
        return None

print("\n" + "="*70)
print("HyenaDNA medium")
HD1 = extract_HyenaDNA(seq1, nb1)
if HD1 is not None:
    HD10 = extract_HyenaDNA(seq10, nb10)
    results.append(evaluate_model('HyenaDNA-medium (256d)', HD1, HD10, y1, v1, y10, v10))
    del HD1, HD10; gc.collect()

# ============================================================================
# Save final comparison table
# ============================================================================
print("\n" + "="*70)
print("FINAL HEAD-TO-HEAD TABLE")
print("="*70)
print(f"{'Model':<30} {'chr10→chr1':<12} {'chr1→chr10':<12} {'CV':<12}")
print("-" * 66)
for r in results:
    print(f"{r['model']:<30} {r['strict_chr10_to_chr1']:<12.4f} "
          f"{r['strict_chr1_to_chr10']:<12.4f} {r['within_chr10_cv']:<12.4f}")

import json
with open(f'{OUT_DIR}/sota_comparison.json', 'w') as f:
    json.dump(results, f, indent=2)
print(f"\nResults saved to {OUT_DIR}/sota_comparison.json")
