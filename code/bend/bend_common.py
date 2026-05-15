"""BEND benchmark utilities — NM-grade, BEND-strict, pre-registered Protocol A+B+C."""
import os, sys, json, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Dict
from pyfaidx import Fasta

BEND_DATA_ROOT = "/root/autodl-tmp/BEND_official/data"
GENOME_38 = "/root/autodl-tmp/exp4_bend/BEND/data/genomes/GRCh38.primary_assembly.genome.fa"
GENOME_37_NOCHR = "/root/autodl-tmp/exp4_bend/BEND/data/genomes/GRCh37.no-chr.fa"

TASK_GENOME = {
    "chromatin_accessibility": GENOME_37_NOCHR,
    "histone_modification": GENOME_37_NOCHR,
    "cpg_methylation": GENOME_38,
}
TASK_NUM_CLASSES = {
    "chromatin_accessibility": 125,
    "histone_modification": 18,
    "cpg_methylation": 7,
}
TASK_WINDOW = {"chromatin_accessibility":512, "histone_modification":512, "cpg_methylation":512}

# ---- pre-registered layer-index formula (Protocol B) ----
def get_layer_indices(n_layers: int) -> List[int]:
    """Pre-registered: 4 evenly-spaced transformer layers, [0, n/3, 2n/3, n-1]."""
    if n_layers >= 4:
        return [0, n_layers // 3, (2 * n_layers) // 3, n_layers - 1]
    elif n_layers >= 1:
        return list(range(n_layers))
    return [0]

# ---- bed I/O (BEND pandas-style) ----
def load_bed_df(task):
    tdir = os.path.join(BEND_DATA_ROOT, task)
    files = sorted([f for f in os.listdir(tdir) if f.endswith('.bed')],
                   key=lambda f: (0 if task in f else 1, len(f)))
    if not files: raise FileNotFoundError(f"no .bed in {tdir}")
    bed_path = os.path.join(tdir, files[0])
    print(f"[bed] {task} <- {bed_path}")
    df = pd.read_csv(bed_path, sep='\t', low_memory=False)
    print(f"  shape={df.shape} cols={list(df.columns)}")
    return df, bed_path

def split_by_split_col(df, max_per_split=None, seed=42):
    split_col = df.columns[-1]
    out = {}
    for sp in ('train','valid','test'):
        sub = df[df[split_col] == sp].reset_index(drop=True)
        if max_per_split and sp in max_per_split and len(sub) > max_per_split[sp]:
            sub = sub.sample(n=max_per_split[sp], random_state=seed).reset_index(drop=True)
        out[sp] = sub
        print(f"  {sp}: {len(sub)}")
    return out

def parse_labels(df, num_classes):
    out = np.zeros((len(df), num_classes), dtype=np.float32)
    labels_str = df['label'].astype(str).values
    skipped = 0
    for i, s in enumerate(labels_str):
        try:
            for idx in s.split(','):
                idx = int(idx.strip())
                if 0 <= idx < num_classes:
                    out[i, idx] = 1.0
        except (ValueError, AttributeError):
            skipped += 1
    if skipped: print(f"  [labels] {skipped} unparseable rows")
    return out

# ---- genome ----
class GenomeReader:
    def __init__(self, fasta_path, use_chr_prefix=None):
        self.fa = Fasta(fasta_path, as_raw=True, sequence_always_upper=True)
        if use_chr_prefix is None:
            use_chr_prefix = next(iter(self.fa.keys())).startswith('chr')
        self.use_chr_prefix = use_chr_prefix
        self.chrom_set = set(self.fa.keys())
        print(f"[genome] {fasta_path} chr-pre={use_chr_prefix} n={len(self.chrom_set)}")

    def normalise(self, c):
        c = str(c).strip()
        if self.use_chr_prefix and not c.startswith('chr'): c = 'chr' + c
        elif not self.use_chr_prefix and c.startswith('chr'): c = c[3:]
        return c

    def fetch(self, chrom, start, end):
        c = self.normalise(chrom)
        if c not in self.chrom_set: return None
        seq = str(self.fa[c][max(0,start):end]).upper()
        if start < 0: seq = 'N' * (-start) + seq
        return seq

# ---- DNA tok ----
FDM_VOCAB = {'A':0, 'C':1, 'G':2, 'T':3, 'N':4}
def fdm_tokenize(seq):
    return torch.tensor([FDM_VOCAB.get(c, 4) for c in seq.upper()], dtype=torch.long)

# ---- generic pad-and-stack helper ----
def _pad_and_stack(outs, dtype=np.float16):
    Lmax = max(o.shape[1] for o in outs)
    D = outs[0].shape[-1]
    N = sum(o.shape[0] for o in outs)
    res = np.zeros((N, Lmax, D), dtype=dtype)
    idx = 0
    for o in outs:
        n, l, d = o.shape
        res[idx:idx+n, :l, :] = o
        idx += n
    return res

# ===================== FDM v3.11 =====================
class FDMWrapper:
    def __init__(self,
                 ckpt_path="/root/autodl-fs/FDM_NM_v311/checkpoints/full_genome_B_v2/best_p1.pt",
                 device="cuda"):
        self.device = device
        for p in ["/root/autodl-fs/FDM_NM_v311/code",
                  "/root/autodl-fs/FDM_NM_v311/code/fdm_core",
                  "/root/autodl-fs/FDM-v2/code/FDM-v2"]:
            if os.path.isdir(p) and p not in sys.path: sys.path.insert(0, p)
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        cfg_model = ckpt['cfg']['model']
        cfg_renamed = {('d_model' if k == 'd' else k): v for k, v in cfg_model.items()}
        from fdm_core.model_v311 import FDMv311
        self.model = FDMv311(**cfg_renamed)
        sd = {k.replace('module.',''): v for k,v in ckpt['model'].items()}
        m, u = self.model.load_state_dict(sd, strict=False)
        if m: print(f"[FDM] missing: {len(m)}, first3: {m[:3]}")
        if u: print(f"[FDM] unexpected: {len(u)}, first3: {u[:3]}")
        self.model.eval().to(device)
        self.n_layers = cfg_renamed['n_layers']
        # forward hook on norm_out for last hidden state (Protocol A)
        self._h = None
        def hook(mod, inp, out): self._h = out.detach()
        self._hook = self.model.norm_out.register_forward_hook(hook)
        with torch.no_grad():
            self._h = None
            _ = self.model(torch.zeros(1, 32, dtype=torch.long, device=device))
        self.embed_dim = self._h.shape[-1]
        print(f"[FDM] n_layers={self.n_layers} embed_dim={self.embed_dim} params={sum(p.numel() for p in self.model.parameters())/1e6:.1f}M")

    def _toks(self, batch, max_len):
        toks = [fdm_tokenize(s[:max_len]) for s in batch]
        L = min(max(t.size(0) for t in toks), max_len)
        ids = torch.full((len(batch), L), FDM_VOCAB['N'], dtype=torch.long)
        for j, t in enumerate(toks): ids[j, :t.size(0)] = t[:L]
        return ids.to(self.device)

    @torch.no_grad()
    def encode(self, sequences, batch_size=8, max_len=4096):
        """Protocol A: last hidden state (B, L, 640)"""
        outs = []
        for i in range(0, len(sequences), batch_size):
            self._h = None
            _ = self.model(self._toks(sequences[i:i+batch_size], max_len))
            outs.append(self._h.float().cpu().numpy().astype(np.float16))
        return _pad_and_stack(outs)

    @torch.no_grad()
    def encode_multi_layer(self, sequences, layer_indices, batch_size=8, max_len=4096):
        """Protocol B: concat hidden states at given layer indices."""
        outs = []
        for i in range(0, len(sequences), batch_size):
            ids = self._toks(sequences[i:i+batch_size], max_len)
            _, hiddens = self.model(ids, return_hiddens=True, hidden_layer_indices=layer_indices)
            stacked = torch.cat([hiddens[li] for li in layer_indices], dim=-1)
            outs.append(stacked.float().cpu().numpy().astype(np.float16))
        return _pad_and_stack(outs)

# ===================== NT-500M =====================
class NT500MWrapper:
    def __init__(self, ckpt_path="/root/autodl-tmp/models_baselines/nt500m", device="cuda"):
        from transformers import AutoTokenizer, AutoModelForMaskedLM
        self.tok = AutoTokenizer.from_pretrained(ckpt_path, trust_remote_code=True)
        self.model = AutoModelForMaskedLM.from_pretrained(
            ckpt_path, trust_remote_code=True, output_hidden_states=True).to(device)
        self.model.eval()
        self.device = device
        self.embed_dim = self.model.config.hidden_size
        self.n_layers = self.model.config.num_hidden_layers
        print(f"[NT500M] n_layers={self.n_layers} embed_dim={self.embed_dim} params={sum(p.numel() for p in self.model.parameters())/1e6:.1f}M")

    def _enc(self, batch, max_len):
        enc = self.tok(batch, return_tensors='pt', padding=True, truncation=True,
                      max_length=max_len // 6 + 8)
        return {k: v.to(self.device) for k, v in enc.items()}

    @torch.no_grad()
    def encode(self, sequences, batch_size=4, max_len=4096):
        outs = []
        for i in range(0, len(sequences), batch_size):
            batch = [s[:max_len] for s in sequences[i:i+batch_size]]
            out = self.model(**self._enc(batch, max_len), output_hidden_states=True)
            h = out.hidden_states[-1].float().cpu().numpy().astype(np.float16)
            outs.append(h)
        return _pad_and_stack(outs)

    @torch.no_grad()
    def encode_multi_layer(self, sequences, layer_indices, batch_size=4, max_len=4096):
        outs = []
        for i in range(0, len(sequences), batch_size):
            batch = [s[:max_len] for s in sequences[i:i+batch_size]]
            out = self.model(**self._enc(batch, max_len), output_hidden_states=True)
            hs = out.hidden_states  # tuple len = n_layers+1, [0]=embed, [i+1]=after block i
            picked = [hs[min(li+1, len(hs)-1)] for li in layer_indices]
            stacked = torch.cat(picked, dim=-1)
            outs.append(stacked.float().cpu().numpy().astype(np.float16))
        return _pad_and_stack(outs)

# ===================== HyenaDNA =====================
class HyenaDNAWrapper:
    def __init__(self, ckpt_path="/autodl-fs/data/baseline_models/hyenadna-tiny", device="cuda"):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.tok = AutoTokenizer.from_pretrained(ckpt_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            ckpt_path, trust_remote_code=True, output_hidden_states=True).to(device)
        self.model.eval()
        self.device = device
        cfg = self.model.config
        self.embed_dim = getattr(cfg, 'hidden_size', getattr(cfg, 'd_model', 128))
        self.n_layers = getattr(cfg, 'num_hidden_layers',
                                getattr(cfg, 'n_layer', getattr(cfg, 'n_layers', 2)))
        print(f"[Hyena] n_layers={self.n_layers} embed_dim={self.embed_dim} params={sum(p.numel() for p in self.model.parameters())/1e6:.1f}M")

    def _enc(self, batch, max_len):
        enc = self.tok(batch, return_tensors='pt', padding=True, truncation=True, max_length=max_len)
        return {k: v.to(self.device) for k, v in enc.items()}

    @torch.no_grad()
    def encode(self, sequences, batch_size=8, max_len=4096):
        outs = []
        for i in range(0, len(sequences), batch_size):
            batch = [s[:max_len] for s in sequences[i:i+batch_size]]
            out = self.model(**self._enc(batch, max_len), output_hidden_states=True)
            h = out.hidden_states[-1].float().cpu().numpy().astype(np.float16)
            outs.append(h)
        return _pad_and_stack(outs)

    @torch.no_grad()
    def encode_multi_layer(self, sequences, layer_indices, batch_size=8, max_len=4096):
        outs = []
        for i in range(0, len(sequences), batch_size):
            batch = [s[:max_len] for s in sequences[i:i+batch_size]]
            out = self.model(**self._enc(batch, max_len), output_hidden_states=True)
            hs = out.hidden_states
            picked = [hs[min(li+1, len(hs)-1)] for li in layer_indices]
            stacked = torch.cat(picked, dim=-1)
            outs.append(stacked.float().cpu().numpy().astype(np.float16))
        return _pad_and_stack(outs)

# ===================== DNABERT-2 =====================
class DNABERT2Wrapper:
    """DNABERT-2 117M. Custom BertModel uses unpadded internal representation,
    so layer outputs are 2D (total_nnz, D). We capture batch/seq_len/indices via
    pre-hook on the model (using the original 0/1 attention_mask) and pad back
    to 3D (B, L, D) for multi-layer extraction. SDPA monkey-patch for flash_attn."""
    def __init__(self, ckpt_path=None, device="cuda"):
        from transformers import AutoTokenizer, AutoModel
        if ckpt_path is None:
            for pp in ["/root/autodl-tmp/baselines/dnabert2",
                       "/root/autodl-fs/FDM_NM_v311/data/baselines/dnabert2-117m"]:
                if os.path.exists(os.path.join(pp, "config.json")):
                    ckpt_path = pp; break
        if ckpt_path is None: raise FileNotFoundError("DNABERT-2 not found")
        self.tok = AutoTokenizer.from_pretrained(ckpt_path, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(ckpt_path, trust_remote_code=True).to(device)
        self.model.eval()
        self.device = device
        self.embed_dim = self.model.config.hidden_size
        self.n_layers = self.model.config.num_hidden_layers
        # SDPA monkey-patch
        bert_mod = None
        for k, v in list(sys.modules.items()):
            if 'dnabert2' in k.lower() and k.endswith('bert_layers'):
                bert_mod = v; break
        if bert_mod is None: raise RuntimeError("dnabert2.bert_layers not in sys.modules")
        def sdpa_qkv(qkv, bias=None):
            if qkv.dim() == 5:
                q, k_, v_ = qkv.unbind(dim=2)
                q = q.transpose(1, 2); k_ = k_.transpose(1, 2); v_ = v_.transpose(1, 2)
                out = F.scaled_dot_product_attention(q, k_, v_, attn_mask=bias)
                return out.transpose(1, 2).contiguous()
            elif qkv.dim() == 4:
                q, k_, v_ = qkv.unbind(dim=1)
                q = q.unsqueeze(0).transpose(1, 2)
                k_ = k_.unsqueeze(0).transpose(1, 2)
                v_ = v_.unsqueeze(0).transpose(1, 2)
                out = F.scaled_dot_product_attention(q, k_, v_, attn_mask=bias)
                return out.transpose(1, 2).squeeze(0).contiguous()
            raise ValueError(f"unexpected qkv shape: {qkv.shape}")
        bert_mod.flash_attn_qkvpacked_func = sdpa_qkv
        # Capture (B, L, indices) via pre-hook on BertModel
        self._ctx = {}
        def model_pre_hook(mod, args, kwargs):
            mask = kwargs.get('attention_mask')
            if mask is None and len(args) > 1: mask = args[1]
            if mask is not None and mask.dim() == 2:
                self._ctx['B'] = mask.shape[0]
                self._ctx['L'] = mask.shape[1]
                self._ctx['indices'] = mask.view(-1).bool().nonzero(as_tuple=False).flatten()
        self.model.register_forward_pre_hook(model_pre_hook, with_kwargs=True)
        # Forward hooks on each BertLayer
        self._layer_outputs = {}
        encoder_layers = None
        for path in ['bert.encoder.layer', 'encoder.layer']:
            try:
                obj = self.model
                for part in path.split('.'): obj = getattr(obj, part)
                if hasattr(obj, '__len__'): encoder_layers = obj; break
            except (AttributeError, TypeError): continue
        if encoder_layers is None:
            print("[DNABERT2] WARN: no encoder layers; Protocol B unavailable")
            self._has_hooks = False
        else:
            self._has_hooks = True
            print(f"[DNABERT2] hooked {len(encoder_layers)} encoder layers")
            for i, layer in enumerate(encoder_layers):
                def make_hook(idx):
                    def hook(mod, inp, out):
                        h = out[0] if isinstance(out, tuple) else out
                        self._layer_outputs[idx] = h.detach()
                    return hook
                layer.register_forward_hook(make_hook(i))
        print(f"[DNABERT2] n_layers={self.n_layers} embed_dim={self.embed_dim} "
              f"params={sum(p.numel() for p in self.model.parameters())/1e6:.1f}M")

    def _enc(self, batch, max_len):
        enc = self.tok(batch, return_tensors='pt', padding=True, truncation=True, max_length=max_len)
        return {k: v.to(self.device) for k, v in enc.items()}

    def _pad_2d_to_3d(self, h):
        """Pad 2D (total_nnz, D) back to 3D (B, L, D) using captured indices."""
        if h.dim() == 3: return h
        if h.dim() != 2: raise ValueError(f"unexpected hidden shape: {h.shape}")
        B = self._ctx.get('B'); L = self._ctx.get('L'); idx = self._ctx.get('indices')
        if None in (B, L, idx) or idx is None:
            return h.unsqueeze(0)  # fallback
        D = h.shape[-1]
        out = torch.zeros(B * L, D, device=h.device, dtype=h.dtype)
        out[idx] = h
        return out.view(B, L, D)

    @torch.no_grad()
    def encode(self, sequences, batch_size=8, max_len=4096):
        outs = []
        for i in range(0, len(sequences), batch_size):
            batch = [s[:max_len] for s in sequences[i:i+batch_size]]
            out = self.model(**self._enc(batch, max_len))
            h = out[0] if isinstance(out, tuple) else out.last_hidden_state
            outs.append(h.float().cpu().numpy().astype(np.float16))
        return _pad_and_stack(outs)

    @torch.no_grad()
    def encode_multi_layer(self, sequences, layer_indices, batch_size=8, max_len=4096):
        if not self._has_hooks: raise RuntimeError("hooks unavailable")
        outs = []
        for i in range(0, len(sequences), batch_size):
            batch = [s[:max_len] for s in sequences[i:i+batch_size]]
            self._layer_outputs.clear()
            _ = self.model(**self._enc(batch, max_len))
            max_idx = max(self._layer_outputs.keys())
            picked = [self._pad_2d_to_3d(self._layer_outputs.get(li, self._layer_outputs[max_idx]))
                      for li in layer_indices]
            stacked = torch.cat(picked, dim=-1)
            outs.append(stacked.float().cpu().numpy().astype(np.float16))
        return _pad_and_stack(outs)


def get_model_wrapper(name, device="cuda"):
    if name == "fdm": return FDMWrapper(device=device)
    if name == "nt500m": return NT500MWrapper(device=device)
    if name == "hyenadna": return HyenaDNAWrapper(device=device)
    if name == "dnabert2": return DNABERT2Wrapper(device=device)
    raise ValueError(f"unknown model: {name} (caduceus excluded: mamba_ssm unavailable)")

# ---- BEND ConvNet head (mirrors bend.models.downstream.CNN) ----
class BENDConvNetHead(nn.Module):
    """BEND-style: per-position logits, mean-pool over L at end (after linear).
    Critical: conv2 outputs num_classes directly (linear in L dimension), then
    mean over positions. This preserves positional info that GELU+mean would erase."""
    def __init__(self, input_dim, num_classes, hidden=128, kernel=3):
        super().__init__()
        pad = kernel // 2
        self.conv1 = nn.Conv1d(input_dim, hidden, kernel, padding=pad)
        self.conv2 = nn.Conv1d(hidden, num_classes, kernel, padding=pad)
    def forward(self, x):
        # x: (B, L, D) -> (B, D, L)
        x = x.transpose(1, 2)
        x = F.gelu(self.conv1(x))
        x = self.conv2(x)             # (B, C, L) per-position logits
        return x.mean(dim=-1)         # (B, C) mean of per-position logits


# ---- cache I/O ----
def make_memmap(path, shape, dtype=np.float16, mode='w+'):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return np.memmap(path, mode=mode, dtype=dtype, shape=shape)

def save_meta(path, info):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path,'w') as f: json.dump(info, f, indent=2)

def load_cache(prefix):
    with open(prefix+".meta.json") as f: meta = json.load(f)
    arr = np.memmap(prefix+".dat", mode='r', dtype=meta['dtype'], shape=tuple(meta['shape']))
    return arr, meta

def bin_pool(h, bin_size):
    L = h.shape[-2]; new_L = L // bin_size
    h = h[..., :new_L*bin_size, :]
    h = h.reshape(h.shape[:-2] + (new_L, bin_size, h.shape[-1]))
    return h.mean(axis=-2).astype(np.float16)

# ---- metrics ----
from sklearn.metrics import roc_auc_score, average_precision_score
def multilabel_metrics(y_true, y_score):
    aucs, aps = [], []
    for c in range(y_true.shape[1]):
        if y_true[:,c].sum() == 0 or y_true[:,c].sum() == len(y_true): continue
        aucs.append(roc_auc_score(y_true[:,c], y_score[:,c]))
        aps.append(average_precision_score(y_true[:,c], y_score[:,c]))
    return {
        'macro_auc': float(np.mean(aucs)) if aucs else float('nan'),
        'macro_ap': float(np.mean(aps)) if aps else float('nan'),
        'n_eval_classes': len(aucs),
    }
