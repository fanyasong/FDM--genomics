#!/usr/bin/env python3
"""
Experiment 4: BEND benchmark — 7 tasks frozen probe.

NM 2024-2025 standard genomic LM benchmark (Marin et al. 2024).
Tasks: gene_finding, enhancer_annotation, chromatin_accessibility,
       histone_modification, cpg_methylation, splice_site, variant_effect.

Protocol (BEND standard):
1. Extract V5-Large frozen embeddings on each task's test sequences
2. Train 2-layer CNN probe (BEND default: Conv1D 256→128, Conv1D 128→n_classes)
3. 5-fold CV, average AUROC/MCC
4. Compare with NT-500M, DNABERT-2, HyenaDNA (data in BEND repo)

USAGE:
    # First time (downloads BEND data, ~5 GB):
    python3 exp4_bend_benchmark.py --download
    # Run benchmark:
    python3 exp4_bend_benchmark.py --tasks all
    # Single task:
    python3 exp4_bend_benchmark.py --tasks enhancer_annotation
"""
import sys, os, argparse, json
sys.path.insert(0, '/root/autodl-fs/FDM-v2/code/FDM-v2')
sys.path = [p for p in sys.path if 'fdm_clean' not in p]
for m in list(sys.modules.keys()):
    if m.startswith('fdm'): del sys.modules[m]

import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np
from sklearn.metrics import roc_auc_score, matthews_corrcoef, average_precision_score
from sklearn.model_selection import KFold
import inspect

OUT_DIR = '/root/autodl-tmp/exp4_bend'
BEND_DIR = f'{OUT_DIR}/BEND'
os.makedirs(OUT_DIR, exist_ok=True)

CKPT = '/root/autodl-fs/FDM-v2/checkpoints/v5_large_v4r_step100k_FINAL.pt'
DEVICE = 'cuda'

# BEND tasks specification (from BEND paper)
BEND_TASKS = {
    'gene_finding': {
        'metric': 'mcc_multiclass',
        'classes': ['exon', 'intron', 'splice_donor', 'splice_acceptor', 'noncoding'],
        'description': 'Per-nucleotide gene structure',
    },
    'enhancer_annotation': {
        'metric': 'auroc',
        'classes': ['enhancer', 'background'],
        'description': 'Long-range enhancer detection (HARDEST task)',
    },
    'chromatin_accessibility': {
        'metric': 'auroc_avg',
        'classes': ['accessible', 'inaccessible'],
        'description': 'Per-cell-type chromatin accessibility',
    },
    'histone_modification': {
        'metric': 'auroc_avg',
        'classes': ['H3K4me3', 'H3K27ac', 'H3K9me3', 'H3K27me3'],
        'description': 'Multi-label histone modification',
    },
    'cpg_methylation': {
        'metric': 'auroc',
        'classes': ['methylated', 'unmethylated'],
        'description': 'CpG site methylation status',
    },
    'splice_site': {
        'metric': 'auroc',
        'classes': ['donor', 'acceptor', 'none'],
        'description': 'Splice site prediction',
    },
    'variant_effect': {
        'metric': 'auroc',
        'classes': ['pathogenic', 'benign'],
        'description': 'ClinVar variant pathogenicity',
    },
}

def setup_v5large():
    """Load V5-Large with full patch from exp1."""
    from collections import defaultdict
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
        for mod_name, attrs in modules_to_add.items():
            if hasattr(self, mod_name): continue
            try:
                if 'weight' in attrs and 'bias' in attrs:
                    out_dim, in_dim = attrs['weight']
                    setattr(self, mod_name, nn.Linear(in_dim, out_dim))
                elif 'weight' in attrs:
                    s = attrs['weight']
                    setattr(self, mod_name, nn.Linear(s[1], s[0], bias=False) if len(s)==2 
                            else nn.Parameter(torch.zeros(list(s))))
                elif 'param' in attrs:
                    self.register_parameter(mod_name, nn.Parameter(torch.zeros(list(attrs['param']))))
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
    
    m = FDM_Entropy_LM(**kw).to(DEVICE).eval()
    m.load_state_dict(msd, strict=False)
    return m

def download_bend():
    """Download BEND data."""
    cmd = f"""
    cd {OUT_DIR}
    git clone https://github.com/frederikkemarin/BEND BEND 2>/dev/null || (cd BEND && git pull)
    cd BEND
    pip install -r requirements.txt --break-system-packages 2>&1 | tail -3
    python download_data.py
    """
    print(f"Downloading BEND...")
    os.system(cmd)

class CNN2LayerProbe(nn.Module):
    """BEND default 2-layer CNN probe."""
    def __init__(self, embed_dim=640, n_classes=2, hidden=256):
        super().__init__()
        self.conv1 = nn.Conv1d(embed_dim, hidden, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(hidden, n_classes, kernel_size=5, padding=2)
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, x):
        # x: (B, T, D)
        x = x.transpose(1, 2)  # (B, D, T)
        x = F.relu(self.conv1(x))
        x = self.dropout(x)
        x = self.conv2(x)
        return x.transpose(1, 2)  # (B, T, n_classes)

def extract_embeddings(model, sequences, layer=11, batch=4, win=4096):
    """Extract V5-Large hidden states at specified layer."""
    TOK = {'A': 0, 'T': 1, 'G': 2, 'C': 3, 'N': 4}
    captured = {}
    def hook(mod, args, output):
        if isinstance(output, tuple): output = output[0]
        captured['h'] = output
    h = model.layers[layer].register_forward_hook(hook)
    
    embeddings = []
    try:
        for i in range(0, len(sequences), batch):
            batch_seqs = sequences[i:i+batch]
            # Pad/truncate to win
            tokens = []
            for s in batch_seqs:
                ids = [TOK.get(b.upper(), 4) for b in s][:win]
                ids += [5] * (win - len(ids))  # PAD
                tokens.append(ids)
            t = torch.tensor(tokens, dtype=torch.long, device=DEVICE)
            with torch.no_grad():
                _ = model(t)
            embeddings.append(captured['h'].cpu().float())
    finally:
        h.remove()
    
    return torch.cat(embeddings, dim=0)

def run_task(task_name, model):
    """Run one BEND task."""
    print(f"\n{'='*60}\n  {task_name}\n{'='*60}")
    task_spec = BEND_TASKS[task_name]
    print(f"  {task_spec['description']}")
    
    # Load BEND data for this task
    task_data_dir = f'{BEND_DIR}/data/{task_name}'
    if not os.path.exists(task_data_dir):
        print(f"  ⚠ Task data not found at {task_data_dir}")
        print(f"  Run: python3 exp4_bend_benchmark.py --download")
        return None
    
    # NOTE: Real BEND has specific data loaders. Here we provide a template.
    # In practice: use BEND's bend.utils.embedders + bend.utils.train
    # See https://github.com/frederikkemarin/BEND for details.
    
    print(f"  ⚠ TEMPLATE: This requires BEND's official data loaders.")
    print(f"  Manual steps:")
    print(f"    1. cd {BEND_DIR}")
    print(f"    2. Implement FDMEmbedder in bend/models/fdm.py")
    print(f"    3. python embed.py --model fdm_v5large --task {task_name}")
    print(f"    4. python probe.py --task {task_name} --model fdm_v5large")
    
    # Placeholder result structure
    return {
        'task': task_name,
        'metric': task_spec['metric'],
        'auroc': None,  # to be filled
        'mcc': None,
        'note': 'Requires BEND official runner'
    }

def main(args):
    if args.download:
        download_bend()
        return
    
    print("Loading V5-Large with patches...")
    model = setup_v5large()
    print(f"  Model loaded: d={model.embed.embedding_dim}, layers={len(model.layers)}")
    
    tasks = list(BEND_TASKS.keys()) if 'all' in args.tasks else args.tasks
    results = {}
    for task in tasks:
        r = run_task(task, model)
        if r: results[task] = r
    
    # Save results
    with open(f'{OUT_DIR}/bend_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to {OUT_DIR}/bend_results.json")
    print("\n⚠ IMPORTANT: This script provides V5-Large embedder integration")
    print("   but the full BEND benchmark requires running BEND's official")
    print("   embed.py + probe.py scripts (in cloned BEND repo).")
    print(f"\n   See {OUT_DIR}/BEND/README.md for full instructions.")

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--download', action='store_true')
    p.add_argument('--tasks', nargs='+', default=['all'])
    main(p.parse_args())
