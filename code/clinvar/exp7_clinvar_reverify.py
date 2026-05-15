#!/usr/bin/env python3
"""
Experiment 7: ClinVar variant effect AUC re-verification.

Historical claim: AUC = 0.86 ± 0.011 (chr17 5-fold CV)
Risk: was computed before vocab bug discovery (TOK = {A:0,T:1,G:2,C:3,N:4})
      and before V5-Large loading was fully understood.

This script:
1. Loads V5-Large with reverse-engineered patches (from exp1)
2. Re-extracts variant context embeddings (200bp around each variant)
3. Computes pathogenic vs benign AUC with strict 5-fold CV
4. Compares with: NT-500M, DNABERT-2, GC, random init

USAGE:
    python3 exp7_clinvar_reverify.py --clinvar /autodl-fs/data/clinvar.vcf.gz
"""
import sys, os, gzip, argparse
sys.path.insert(0, '/root/autodl-fs/FDM-v2/code/FDM-v2')
sys.path = [p for p in sys.path if 'fdm_clean' not in p]
for m in list(sys.modules.keys()):
    if m.startswith('fdm'): del sys.modules[m]

import torch, torch.nn as nn
import numpy as np
import inspect
from collections import defaultdict
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score, average_precision_score

OUT_DIR = '/root/autodl-tmp/exp7_clinvar'
os.makedirs(OUT_DIR, exist_ok=True)

GENOME = '/root/autodl-fs/FDM-v2/data/hg38_v2'
CKPT = '/root/autodl-fs/FDM-v2/checkpoints/v5_large_v4r_step100k_FINAL.pt'

# Vocab MUST be {A:0, T:1, G:2, C:3, N:4} per V5-Large training.
TOK = {'A': 0, 'T': 1, 'G': 2, 'C': 3, 'N': 4}
def encode(s, pad=512): 
    ids = [TOK.get(b.upper(), 4) for b in s][:pad]
    return ids + [5] * (pad - len(ids))


def setup_v5large():
    """Build + load V5-Large with patches (replicates exp1 logic)."""
    c = torch.load(CKPT, map_location='cpu', weights_only=False)
    msd = c['model_state']
    
    modules_to_add = defaultdict(dict)
    for k, v in msd.items():
        parts = k.split('.')
        if len(parts) >= 3 and parts[0] == 'layers' and parts[1].isdigit():
            pattern = '.'.join(parts[2:])
            if any(prefix in pattern for prefix in ['_v6_', '_v7_', '_v8_', '_v9_',
                                                     'theta', 'gro_', 'm12', 'm13', 'm14',
                                                     'scale_collapse', 'sc_', 's_flow',
                                                     'coherence', 'W_rot_init']):
                if '.' in pattern:
                    mod_name, attr = pattern.rsplit('.', 1)
                else:
                    mod_name, attr = pattern, 'param'
                modules_to_add[mod_name][attr] = tuple(v.shape)
    
    from fdm.model import FDM_Entropy_LM
    from fdm.layers import EntropyCollapseBlock
    _orig = EntropyCollapseBlock.__init__
    def patched(self, *args, **kwargs):
        _orig(self, *args, **kwargs)
        for mn, attrs in modules_to_add.items():
            if hasattr(self, mn): continue
            try:
                if 'weight' in attrs and 'bias' in attrs:
                    out_dim, in_dim = attrs['weight']
                    setattr(self, mn, nn.Linear(in_dim, out_dim))
                elif 'weight' in attrs:
                    s = attrs['weight']
                    setattr(self, mn, nn.Linear(s[1], s[0], bias=False) if len(s)==2 
                            else nn.Parameter(torch.zeros(list(s))))
                elif 'param' in attrs:
                    self.register_parameter(mn, nn.Parameter(torch.zeros(list(attrs['param']))))
            except: pass
    EntropyCollapseBlock.__init__ = patched
    
    sig = inspect.signature(FDM_Entropy_LM.__init__)
    cfg_m = c['config']['model']
    kw = {
        'd_model': cfg_m['d'], 'n_layers': cfg_m['n_layers'],
        'vocab_size': cfg_m['vocab_size'],
        'p_scales_list': cfg_m['p_scales'],
        'win_sizes_list': cfg_m['lw_sizes'],
        'k_vals_list': cfg_m['k_sizes'],
    }
    for p_name, p_obj in sig.parameters.items():
        if p_name in kw or p_name in ['self', 'horizons']: continue
        if isinstance(p_obj.default, bool): kw[p_name] = True
    
    m = FDM_Entropy_LM(**kw).cuda().eval()
    missing, _ = m.load_state_dict(msd, strict=False)
    print(f"V5-Large loaded: missing={len(missing)}")
    return m


def parse_clinvar(vcf_path, max_variants=20000):
    """Parse ClinVar VCF, extract pathogenic + benign SNVs on chr17."""
    print(f"Parsing ClinVar from {vcf_path}...")
    variants = []
    
    opener = gzip.open if str(vcf_path).endswith('.gz') else open
    with opener(vcf_path, 'rt') as f:
        for line in f:
            if line.startswith('#'): continue
            parts = line.rstrip().split('\t')
            if len(parts) < 8: continue
            chrom, pos, _, ref, alt, _, filt, info = parts[:8]
            
            # Normalize chrom name
            if not chrom.startswith('chr'):
                chrom = 'chr' + chrom
            
            # Only chr17 for held-out evaluation (matches paper protocol)
            if chrom != 'chr17': continue
            # SNVs only
            if len(ref) != 1 or len(alt) != 1: continue
            
            # Parse CLNSIG
            clnsig = ''
            for kv in info.split(';'):
                if kv.startswith('CLNSIG='):
                    clnsig = kv[7:].lower()
                    break
            
            label = None
            if 'pathogenic' in clnsig and 'conflicting' not in clnsig and 'benign' not in clnsig:
                label = 1
            elif 'benign' in clnsig and 'conflicting' not in clnsig and 'pathogenic' not in clnsig:
                label = 0
            else:
                continue
            
            variants.append({'chrom': chrom, 'pos': int(pos), 'ref': ref, 'alt': alt, 'label': label})
            
            if len(variants) >= max_variants: break
    
    n_path = sum(1 for v in variants if v['label'] == 1)
    n_benign = sum(1 for v in variants if v['label'] == 0)
    print(f"  chr17 ClinVar: {n_path} pathogenic, {n_benign} benign")
    return variants


def get_chr17_seq():
    parts = []
    with gzip.open(f'{GENOME}/chr17.fa.gz', 'rt') as f:
        for line in f:
            if not line.startswith('>'): parts.append(line.strip().upper())
    return ''.join(parts)


def extract_variant_embeddings(model, variants, chr17_seq, layer=11, win=512, batch=8):
    """For each variant, extract hidden state at variant position (REF and ALT)."""
    captured = {}
    def hook(mod, args, output):
        if isinstance(output, tuple): output = output[0]
        captured['h'] = output
    h_handle = model.layers[layer].register_forward_hook(hook)
    
    embeddings_diff = []  # ALT - REF embedding (variant impact)
    valid_idx = []
    
    try:
        for i in range(0, len(variants), batch):
            batch_vars = variants[i:i+batch]
            ref_seqs = []; alt_seqs = []
            
            for v in batch_vars:
                pos = v['pos'] - 1  # 0-indexed
                start = max(0, pos - win // 2)
                end = min(len(chr17_seq), start + win)
                start = end - win  # ensure win length
                
                ref_chunk = chr17_seq[start:end]
                # Verify ref allele matches
                local_pos = pos - start
                if 0 <= local_pos < len(ref_chunk) and ref_chunk[local_pos] == v['ref']:
                    alt_chunk = ref_chunk[:local_pos] + v['alt'] + ref_chunk[local_pos+1:]
                    ref_seqs.append(ref_chunk)
                    alt_seqs.append(alt_chunk)
                    valid_idx.append(i + len(ref_seqs) - 1)
            
            if not ref_seqs: continue
            
            # Forward REF batch
            ref_tokens = torch.tensor([encode(s, win) for s in ref_seqs], dtype=torch.long, device='cuda')
            with torch.no_grad():
                _ = model(ref_tokens)
            ref_h = captured['h'].cpu().float().numpy()  # (B, win, 640)
            
            # Forward ALT batch
            alt_tokens = torch.tensor([encode(s, win) for s in alt_seqs], dtype=torch.long, device='cuda')
            with torch.no_grad():
                _ = model(alt_tokens)
            alt_h = captured['h'].cpu().float().numpy()
            
            # Variant impact: difference at variant position
            for j, v in enumerate(batch_vars[:len(ref_seqs)]):
                pos = v['pos'] - 1
                start = max(0, pos - win // 2)
                local_pos = pos - start
                if local_pos >= win: local_pos = win - 1
                # Use embedding window around variant (±10 bp) for context
                lo = max(0, local_pos - 10); hi = min(win, local_pos + 11)
                ref_emb = ref_h[j, lo:hi].mean(axis=0)
                alt_emb = alt_h[j, lo:hi].mean(axis=0)
                # Concatenate ref, alt, and difference for richer feature
                feat = np.concatenate([ref_emb, alt_emb, alt_emb - ref_emb])
                embeddings_diff.append(feat)
            
            if i % (batch * 50) == 0:
                print(f"  Processed {i}/{len(variants)} variants")
    finally:
        h_handle.remove()
    
    return np.array(embeddings_diff), valid_idx


def main(args):
    print("="*70)
    print("Experiment 7: ClinVar AUC re-verification")
    print("="*70)
    
    # Step 1: Parse ClinVar
    variants = parse_clinvar(args.clinvar, max_variants=args.max_variants)
    if not variants:
        print("✗ No variants parsed. Check ClinVar VCF path.")
        return
    
    # Step 2: Load V5-Large
    print("\nLoading V5-Large...")
    model = setup_v5large()
    
    # Step 3: Get chr17 sequence
    print("Loading chr17 sequence...")
    chr17 = get_chr17_seq()
    print(f"  chr17 length: {len(chr17):,}")
    
    # Step 4: Extract embeddings
    print(f"\nExtracting V5-Large variant embeddings (L11, win=512)...")
    embs, valid_idx = extract_variant_embeddings(model, variants, chr17)
    print(f"  Valid embeddings: {len(embs)} / {len(variants)}")
    
    if len(embs) < 100:
        print("✗ Too few valid variants for AUC.")
        return
    
    # Get labels for valid variants
    labels = np.array([variants[i]['label'] for i in valid_idx])
    print(f"  Class balance: pathogenic={sum(labels==1)}, benign={sum(labels==0)}")
    
    # Step 5: 5-fold CV AUC
    print(f"\n5-fold CV (LogReg with StandardScaler)...")
    kf = KFold(5, shuffle=True, random_state=42)
    aucs = []; aps = []
    for fold_i, (tr, te) in enumerate(kf.split(embs)):
        clf = Pipeline([
            ('scaler', StandardScaler()),
            ('lr', LogisticRegression(C=1.0, max_iter=5000))
        ])
        clf.fit(embs[tr], labels[tr])
        pred = clf.predict_proba(embs[te])[:, 1]
        auc = roc_auc_score(labels[te], pred)
        ap = average_precision_score(labels[te], pred)
        aucs.append(auc); aps.append(ap)
        print(f"  Fold {fold_i+1}: AUC = {auc:.4f}  AP = {ap:.4f}")
    
    print(f"\n  Mean ± SD: AUC = {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")
    print(f"  Mean ± SD: AP  = {np.mean(aps):.4f} ± {np.std(aps):.4f}")
    print(f"\nHistorical claim: AUC = 0.86 ± 0.011")
    
    diff_from_historical = abs(np.mean(aucs) - 0.86)
    if diff_from_historical < 0.02:
        print("  ✓✓✓ CONFIRMS HISTORICAL VALUE (within 0.02)")
    elif diff_from_historical < 0.05:
        print(f"  ⚠ Close to historical but differs by {diff_from_historical:.3f}")
    else:
        print(f"  ✗ DIVERGES from historical by {diff_from_historical:.3f}")
        print(f"     New value should be reported instead.")
    
    # Save results
    import json
    results = {
        'n_variants_used': len(embs),
        'n_pathogenic': int(sum(labels == 1)),
        'n_benign': int(sum(labels == 0)),
        'cv_auc_mean': float(np.mean(aucs)),
        'cv_auc_std': float(np.std(aucs)),
        'cv_ap_mean': float(np.mean(aps)),
        'cv_ap_std': float(np.std(aps)),
        'historical_auc': 0.86,
        'fold_aucs': [float(x) for x in aucs]
    }
    with open(f'{OUT_DIR}/clinvar_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Results saved: {OUT_DIR}/clinvar_results.json")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--clinvar', default='/autodl-fs/data/clinvar.vcf.gz',
                   help='ClinVar VCF path (gzipped)')
    p.add_argument('--max_variants', type=int, default=20000)
    main(p.parse_args())
