#!/usr/bin/env python3
"""Phase 2 region tasks: BEND-strict protocol.
- Pandas-loaded .bed w/ header, label col = 'label', split col = last.
- Window from row[start:end] directly (BEND fasta.fetch behaviour).
- Multi-hot labels via comma-split (BEND multi_hot).
- BENDConvNetHead: conv-gelu-conv-gelu-meanpool-linear (matches BEND CNN
  with output_downsample_window=full_len, encoder=None).
- BCE loss, AdamW lr=3e-3 wd=0.01, 100 epochs, early-stop on valid macro AUC.
- 5 seeds.
- Per-position embedding cache (bin=8) to disk; cleanup after each (model,task).
"""
import argparse, os, json, time, gc
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import sys
sys.path.insert(0, "/root/autodl-tmp/bend_v4/scripts")
from bend_common import (get_model_wrapper, GenomeReader, load_bed_df,
                          split_by_split_col, parse_labels, TASK_GENOME,
                          TASK_NUM_CLASSES, TASK_WINDOW, BENDConvNetHead,
                          make_memmap, save_meta, load_cache, bin_pool,
                          multilabel_metrics)

RESULTS = "/root/autodl-tmp/bend_v4/results"
CACHE = "/root/autodl-tmp/bend_v4/cache"
for d in [RESULTS, CACHE]: os.makedirs(d, exist_ok=True)

BIN = 8
TRAIN_CAP = 100_000
VALID_CAP = 30_000
TEST_CAP = 100_000   # cap test for cache size; can raise if disk allows
SMOKE_CAP = 200

def fetch_seq(genome, row, window):
    """BEND fasta.fetch(chrom, start, end). Window guaranteed by .bed (always 512)."""
    chrom = row['chromosome']; start = int(row['start']); end = int(row['end'])
    seq = genome.fetch(chrom, start, end)
    if seq is None: seq = ''
    if len(seq) < window: seq = seq + 'N'*(window - len(seq))
    elif len(seq) > window: seq = seq[:window]
    return seq

def extract_cache(model_name, task, df, labels, genome, window, prefix, batch_size=4):
    model = get_model_wrapper(model_name)
    # probe shape
    sample = [fetch_seq(genome, df.iloc[0], window)]
    sample_h = model.encode(sample, batch_size=1, max_len=window)
    sample_p = bin_pool(sample_h, BIN)
    _, Lp, D = sample_p.shape
    N = len(df)
    print(f"[cache] {prefix} N={N} L={Lp} D={D} (bin={BIN})")
    arr = make_memmap(prefix+".dat", (N, Lp, D), dtype=np.float16, mode='w+')
    np.save(prefix+".labels.npy", labels)
    for i in tqdm(range(0, N, batch_size), desc=f"enc {model_name}/{task}/{os.path.basename(prefix)}"):
        chunk = df.iloc[i:i+batch_size]
        seqs = [fetch_seq(genome, chunk.iloc[j], window) for j in range(len(chunk))]
        h = model.encode(seqs, batch_size=batch_size, max_len=window)
        hp = bin_pool(h, BIN)
        # pad/clip
        ln = hp.shape[1]
        if ln < Lp: 
            tmp = np.zeros((hp.shape[0], Lp, D), dtype=np.float16)
            tmp[:, :ln, :] = hp; hp = tmp
        arr[i:i+len(chunk), :, :] = hp[:, :Lp, :]
    arr.flush()
    save_meta(prefix+".meta.json",
              {"shape":[N,Lp,D],"dtype":"float16","model":model_name,
               "task":task,"bin_size":BIN,"window_bp":window})
    del model; gc.collect(); torch.cuda.empty_cache()
    return Lp, D

class CachedDS(Dataset):
    def __init__(self, prefix):
        self.arr, self.meta = load_cache(prefix)
        self.labels = np.load(prefix+".labels.npy")
    def __len__(self): return len(self.labels)
    def __getitem__(self, i):
        return np.array(self.arr[i], dtype=np.float32), self.labels[i]

def train_head(tr_p, va_p, te_p, num_classes, seed=42, epochs=100,
               patience=10, lr=3e-3, wd=0.01, batch_size=256, device="cuda"):
    torch.manual_seed(seed); np.random.seed(seed)
    tr = CachedDS(tr_p); va = CachedDS(va_p); te = CachedDS(te_p)
    print(f"  [head] tr={len(tr)} va={len(va)} te={len(te)} D={tr.arr.shape[-1]}")
    head = BENDConvNetHead(tr.arr.shape[-1], num_classes).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.BCEWithLogitsLoss()
    def coll(b):
        xs = np.stack([x[0] for x in b]); ys = np.stack([x[1] for x in b])
        return torch.from_numpy(xs).float(), torch.from_numpy(ys).float()
    tl = DataLoader(tr, batch_size=batch_size, shuffle=True, collate_fn=coll, num_workers=2)
    vl = DataLoader(va, batch_size=batch_size, collate_fn=coll, num_workers=2)
    el = DataLoader(te, batch_size=batch_size, collate_fn=coll, num_workers=2)
    best = -1; best_st = None; ni = 0
    t_ep = time.time()
    for ep in range(epochs):
        head.train(); tot = 0; n = 0
        for xb, yb in tl:
            xb=xb.to(device); yb=yb.to(device)
            opt.zero_grad(); l = loss_fn(head(xb), yb)
            l.backward(); opt.step()
            tot += l.item()*xb.size(0); n += xb.size(0)
        head.eval()
        with torch.no_grad():
            ss=[]; ll=[]
            for xb,yb in vl:
                ss.append(head(xb.to(device)).cpu().numpy()); ll.append(yb.numpy())
            v_score=np.concatenate(ss); v_lab=np.concatenate(ll)
            v_auc = multilabel_metrics(v_lab, v_score)['macro_auc']
        elapsed = time.time()-t_ep
        if ep % 5 == 0 or ep == epochs-1:
            print(f"    ep{ep:03d} loss={tot/n:.4f} val_auc={v_auc:.4f} ({elapsed:.0f}s)")
        if v_auc > best + 1e-4:
            best=v_auc; best_st={k:v.cpu().clone() for k,v in head.state_dict().items()}; ni=0
        else:
            ni += 1
            if ni >= patience: print(f"    early stop ep{ep} best={best:.4f}"); break
    head.load_state_dict(best_st); head.eval()
    with torch.no_grad():
        ss=[]; ll=[]
        for xb,yb in el:
            ss.append(head(xb.to(device)).cpu().numpy()); ll.append(yb.numpy())
        t_score=np.concatenate(ss); t_lab=np.concatenate(ll)
        tm = multilabel_metrics(t_lab, t_score)
    tm['best_valid_macro_auc']=float(best); tm['seed']=seed
    return tm

def run_one(model_name, task, smoke=False, seeds=(42,123,456,789,2024),
            cleanup=False):
    print(f"\n{'='*60}\nPHASE 2: {model_name} / {task} smoke={smoke}\n{'='*60}")
    t0 = time.time()
    nc = TASK_NUM_CLASSES[task]; window = TASK_WINDOW[task]
    genome = GenomeReader(TASK_GENOME[task])
    df, _ = load_bed_df(task)
    if smoke:
        caps = {'train':SMOKE_CAP,'valid':SMOKE_CAP//2,'test':SMOKE_CAP}
    else:
        caps = {'train':TRAIN_CAP,'valid':VALID_CAP,'test':TEST_CAP}
    splits = split_by_split_col(df, max_per_split=caps)
    labels = {sp: parse_labels(splits[sp], nc) for sp in ('train','valid','test')}
    pref = {sp: os.path.join(CACHE, f"{model_name}_{task}_{sp}{'_smoke' if smoke else ''}")
            for sp in ('train','valid','test')}
    for sp in ('train','valid','test'):
        if os.path.exists(pref[sp]+".meta.json") and not smoke:
            print(f"  cache hit: {pref[sp]}"); continue
        extract_cache(model_name, task, splits[sp], labels[sp], genome, window, pref[sp])
    seed_list = (42,) if smoke else seeds
    results = []
    for s in seed_list:
        print(f"  --- seed {s} ---")
        m = train_head(pref['train'], pref['valid'], pref['test'],
                       num_classes=nc, seed=s,
                       epochs=3 if smoke else 100,
                       patience=2 if smoke else 10)
        results.append(m)
        print(f"  seed {s}: test_auc={m['macro_auc']:.4f}")
    aucs = [r['macro_auc'] for r in results if not np.isnan(r['macro_auc'])]
    aps = [r['macro_ap'] for r in results if not np.isnan(r['macro_ap'])]
    summ = {'model':model_name,'task':task,
            'mean_macro_auc':float(np.mean(aucs)),
            'std_macro_auc':float(np.std(aucs)) if len(aucs)>1 else 0.0,
            'mean_macro_ap':float(np.mean(aps)),
            'std_macro_ap':float(np.std(aps)) if len(aps)>1 else 0.0,
            'n_seeds':len(results),'per_seed':results,
            'window_bp':window,'bin_size':BIN,
            'caps':caps,'elapsed_s':round(time.time()-t0,1)}
    out_p = os.path.join(RESULTS, f"phase2_{model_name}_{task}{'_smoke' if smoke else ''}.json")
    with open(out_p,'w') as f: json.dump(summ, f, indent=2)
    print(f"[RESULT] {model_name}/{task}: AUC={summ['mean_macro_auc']:.4f}±{summ['std_macro_auc']:.4f}  -> {out_p}")
    if cleanup and not smoke:
        for sp in ('train','valid','test'):
            for ext in ('.dat','.labels.npy','.meta.json'):
                p = pref[sp]+ext
                if os.path.exists(p): os.remove(p)
        print(f"  cache cleaned: {model_name}/{task}")
    return summ

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["fdm","nt500m","hyenadna"])
    p.add_argument("--task", choices=["chromatin_accessibility","histone_modification","cpg_methylation"])
    p.add_argument("--all", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--cleanup", action="store_true")
    a = p.parse_args()
    if a.smoke:
        run_one(a.model or "hyenadna", a.task or "cpg_methylation", smoke=True)
        print(">> SMOKE DONE <<"); return
    tasks = ["cpg_methylation","histone_modification","chromatin_accessibility"]  # smaller first
    models = ["hyenadna","fdm","nt500m"]
    if a.all:
        results = {}
        for t in tasks:
            for m in models:
                try: results[f"{m}_{t}"] = run_one(m, t, cleanup=a.cleanup)
                except Exception as e:
                    import traceback; traceback.print_exc()
                    results[f"{m}_{t}"] = {"error":str(e)}
                with open(os.path.join(RESULTS,"phase2_summary.json"),'w') as f:
                    json.dump(results, f, indent=2)
        print("\n=== PHASE 2 SUMMARY ===")
        for k,v in results.items():
            if v and 'mean_macro_auc' in v:
                print(f"  {v['model']:10} {v['task']:28} AUC={v['mean_macro_auc']:.4f}±{v['std_macro_auc']:.4f}")
            else: print(f"  {k} ERROR")
    else:
        run_one(a.model, a.task, cleanup=a.cleanup)

if __name__ == "__main__": main()
