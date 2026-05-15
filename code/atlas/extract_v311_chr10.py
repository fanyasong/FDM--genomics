"""
v3.11 chr10 atlas extraction. Same protocol as Pipeline A (chr1).
chr10 IS in v3.11 training; this gives in-distribution V5 scores.
Useful for: paper-protocol logistic probe & comparison to chr1 (holdout).
"""
import os, sys, time, numpy as np, torch
sys.path.insert(0, '/root/autodl-fs/FDM_NM_v311/code')
from fdm_core.model_v311 import FDMv311

CKPT = '/root/autodl-fs/FDM_NM_v311/checkpoints/full_genome_B_v2/best_p1.pt'
FASTA = '/root/autodl-tmp/exp4_bend/BEND/data/genomes/GRCh38.primary_assembly.genome.fa'
OUT_DIR = '/root/autodl-tmp/v3_11_atlases'
WIN = 4096; STRIDE = 2048; CENTER_S = 1024; CENTER_E = 3072
BATCH = 4; BIN_SIZE = 200
TARGET_LAYERS = [3, 6, 11]

print("="*78, flush=True)
print("Pipeline A2: chr10 V5 atlas extraction using v3.11 88M ckpt", flush=True)
print("="*78, flush=True)

# Load chr10
print("\n[1/4] Loading chr10...", flush=True)
chr10_seq = None
with open(FASTA) as f:
    cur = None; buf = []
    for line in f:
        if line.startswith('>'):
            if cur == 'chr10':
                chr10_seq = ''.join(buf).upper(); break
            cur = line.strip().split()[0][1:]
            buf = []
        else:
            if cur == 'chr10':
                buf.append(line.strip())
    if chr10_seq is None and cur == 'chr10':
        chr10_seq = ''.join(buf).upper()
L = len(chr10_seq)
print(f"  chr10 length: {L:,}", flush=True)

# Tokenize
arr = np.frombuffer(chr10_seq.encode('ascii'), dtype=np.uint8)
chr10_tok = np.full(L, 4, dtype=np.int64)
chr10_tok[arr == ord('A')] = 0
chr10_tok[arr == ord('C')] = 1
chr10_tok[arr == ord('G')] = 2
chr10_tok[arr == ord('T')] = 3
del chr10_seq, arr

# Model
print("\n[2/4] Loading v3.11 model...", flush=True)
device = 'cuda'
model = FDMv311(d_model=640, n_layers=12, vocab_size=6, max_seq_len=WIN).to(device)
ck = torch.load(CKPT, map_location=device, weights_only=False)
model.load_state_dict(ck['model'])
model.eval()
print(f"  loaded, step={ck.get('step')}, AUC={ck.get('best_auc'):.4f}", flush=True)

# Forward
print("\n[3/4] Forward sliding window...", flush=True)
n_w = max(1, (L - WIN) // STRIDE + 1)
hn_L3 = np.zeros(L, dtype=np.float32)
hn_L6 = np.zeros(L, dtype=np.float32)
hn_L11 = np.zeros(L, dtype=np.float32)
count = np.zeros(L, dtype=np.int8)
t0 = time.time()
LOG = 200

with torch.inference_mode():
    batch_buf = []
    win_s = []
    n_done = 0
    for w in range(n_w):
        s = w * STRIDE; e = s + WIN
        if e > L:
            a = np.full(WIN, 4, dtype=np.int64)
            a[:L-s] = chr10_tok[s:L]
        else:
            a = chr10_tok[s:e]
        batch_buf.append(a); win_s.append(s)
        if len(batch_buf) == BATCH or w == n_w - 1:
            xb = torch.from_numpy(np.stack(batch_buf)).long().to(device)
            with torch.amp.autocast(device, dtype=torch.bfloat16):
                _, hiddens = model(xb, return_hiddens=True, hidden_layer_indices=TARGET_LAYERS)
                n3 = hiddens[3].float().norm(dim=-1).cpu().numpy()
                n6 = hiddens[6].float().norm(dim=-1).cpu().numpy()
                n11 = hiddens[11].float().norm(dim=-1).cpu().numpy()
            for b in range(len(batch_buf)):
                ss = win_s[b]
                cs = ss + CENTER_S
                ce = min(ss + CENTER_E, L)
                wcs = CENTER_S
                wce = CENTER_S + (ce - cs)
                hn_L3[cs:ce] = n3[b, wcs:wce]
                hn_L6[cs:ce] = n6[b, wcs:wce]
                hn_L11[cs:ce] = n11[b, wcs:wce]
                count[cs:ce] = 1
            n_done += len(batch_buf)
            batch_buf = []; win_s = []
            if n_done % (BATCH * LOG) == 0 or w == n_w - 1:
                el = time.time() - t0
                eta = el / n_done * (n_w - n_done)
                print(f"  [{n_done:>6d}/{n_w}] {n_done/n_w*100:.1f}% elapsed={el/60:.1f}min eta={eta/60:.1f}min", flush=True)

# Bin
print(f"\n[4/4] Binning...", flush=True)
n_bins = L // BIN_SIZE
def b_mean(a, m):
    o = np.zeros(n_bins, dtype=np.float32)
    for i in range(n_bins):
        s = i * BIN_SIZE
        sl = m[s:s+BIN_SIZE]
        if sl.sum() == 0: continue
        o[i] = a[s:s+BIN_SIZE][sl > 0].mean()
    return o
b_L11 = b_mean(hn_L11, count)
b_L6 = b_mean(hn_L6, count)
b_L3 = b_mean(hn_L3, count)
print(f"  bins: {n_bins}, L11 mean={b_L11.mean():.3f}", flush=True)

out = f'{OUT_DIR}/v311_chr10_atlas.npz'
np.savez_compressed(out,
    hn_L11_bins=b_L11, hn_L6_bins=b_L6, hn_L3_bins=b_L3,
    coverage=count[::BIN_SIZE].astype(np.uint8),
    bin_size=BIN_SIZE, n_bins=n_bins, chr_length=L,
    chrom='chr10', is_in_training=True,
    ckpt_step=ck.get('step'), ckpt_auc=ck.get('best_auc'))
print(f"\n✅ Saved: {out}", flush=True)
