import sys, os, gzip, time, gc
if '/root/autodl-fs/FDM-v2/code/FDM-v2' not in sys.path:
    sys.path.insert(0, '/root/autodl-fs/FDM-v2/code/FDM-v2')
for m in list(sys.modules.keys()):
    if m.startswith('fdm'): del sys.modules[m]

import torch, numpy as np, inspect

CKPT = '/root/autodl-fs/FDM-v2/checkpoints/v5_large_v4r_step100k_FINAL.pt'
GENOME = '/root/autodl-fs/FDM-v2/data/hg38_v2'
OUT_DIR = '/root/autodl-tmp/hidden_640d'
os.makedirs(OUT_DIR, exist_ok=True)

c = torch.load(CKPT, map_location='cpu', weights_only=False)
from fdm.model import FDM_Entropy_LM
sig = inspect.signature(FDM_Entropy_LM.__init__)
cfg_m = c['config']['model']
kw = {'d_model': cfg_m['d'], 'n_layers': cfg_m['n_layers'],
      'vocab_size': cfg_m['vocab_size'], 'p_scales_list': cfg_m['p_scales'],
      'win_sizes_list': cfg_m['lw_sizes'], 'k_vals_list': cfg_m['k_sizes']}
for p_name, p_obj in sig.parameters.items():
    if p_name in kw or p_name in ['self', 'horizons']: continue
    if isinstance(p_obj.default, bool): kw[p_name] = False

m = FDM_Entropy_LM(**kw).cuda().eval()
missing, _ = m.load_state_dict(c['model_state'], strict=False)
print(f"V5-Large loaded (missing={len(missing)} dead modules, OK)", flush=True)

WIN = 4096; BIN = 200; STRIDE = WIN  # non-overlap
TOK = {'A': 0, 'T': 1, 'G': 2, 'C': 3, 'N': 4}

def encode(s):
    ids = [TOK.get(b, 4) for b in s]
    return ids + [5] * (WIN - len(ids))

LAYERS_TO_EXTRACT = [3, 6, 11]

for chrom in ['chr1', 'chr10']:
    print(f"\n=== Extracting {chrom} ===", flush=True)
    parts = []
    with gzip.open(f'{GENOME}/{chrom}.fa.gz', 'rt') as f:
        for line in f:
            if not line.startswith('>'): parts.append(line.strip().upper())
    seq = ''.join(parts)
    L = len(seq)
    nb = L // BIN
    print(f"  {chrom}: L={L:,}, nb={nb:,}, windows={L//STRIDE:,}", flush=True)

    # Allocate output: (nb, 640) per layer
    outs = {li: np.zeros((nb, 640), dtype=np.float16) for li in LAYERS_TO_EXTRACT}

    # Hooks
    captured = {}
    handles = []
    for li in LAYERS_TO_EXTRACT:
        def make_hook(layer_id):
            def h(mod, args, output):
                if isinstance(output, tuple): output = output[0]
                captured[layer_id] = output
            return h
        handles.append(m.layers[li].register_forward_hook(make_hook(li)))

    BATCH = 4
    n_win = (L - WIN) // STRIDE + 1
    t0 = time.time()
    
    with torch.no_grad():
        for batch_start in range(0, n_win, BATCH):
            batch_seqs = []
            batch_starts = []
            for i in range(batch_start, min(batch_start + BATCH, n_win)):
                s = i * STRIDE
                if s + WIN > L: break
                window_seq = seq[s:s + WIN]
                batch_seqs.append(encode(window_seq))
                batch_starts.append(s)
            if not batch_seqs: break

            tokens = torch.tensor(batch_seqs, dtype=torch.long, device='cuda')
            _ = m(tokens)

            for li in LAYERS_TO_EXTRACT:
                h = captured[li]  # (B, WIN, 640)
                for j, ws in enumerate(batch_starts):
                    # Aggregate to 200bp bins
                    h_seq = h[j].cpu().float().numpy()  # (WIN, 640)
                    n_bins_in_win = WIN // BIN  # 20
                    bin_start_idx = ws // BIN
                    for k in range(n_bins_in_win):
                        bi = bin_start_idx + k
                        if bi >= nb: break
                        outs[li][bi] = h_seq[k*BIN:(k+1)*BIN].mean(axis=0).astype(np.float16)

            if batch_start % (BATCH * 200) == 0:
                elapsed = time.time() - t0
                eta = elapsed / max(batch_start + BATCH, 1) * (n_win - batch_start - BATCH) / 60
                print(f"  {batch_start}/{n_win} ({100*(batch_start+BATCH)/n_win:.1f}%)  "
                      f"elapsed={elapsed:.0f}s  ETA={eta:.1f}min", flush=True)

    for h in handles: h.remove()

    # Save
    for li in LAYERS_TO_EXTRACT:
        out_fp = f'{OUT_DIR}/{chrom}_L{li}_hidden_640d.npy'
        np.save(out_fp, outs[li])
        print(f"  Saved: {out_fp} ({outs[li].nbytes / 1e9:.2f} GB)", flush=True)
    gc.collect()
    torch.cuda.empty_cache()

print("\n✓ All hidden states extracted", flush=True)
