#!/usr/bin/env python3
"""Phase 1: zero-shot variant_effects (BEND Table 5 protocol)."""
import argparse, os, json, time
import numpy as np
import torch
from tqdm import tqdm
import sys
sys.path.insert(0, "/root/autodl-tmp/bend_v4/scripts")
from bend_common import (get_model_wrapper, GenomeReader, load_bed_with_splits,
                          TASK_GENOME, VARIANT_WINDOW_BP, binary_metrics)

RESULTS = "/root/autodl-tmp/bend_v4/results"
LOGS = "/root/autodl-tmp/bend_v4/logs"
os.makedirs(RESULTS, exist_ok=True); os.makedirs(LOGS, exist_ok=True)

def parse_variant(row):
    chrom = row[0]
    try: pos = int(row[1])
    except: return None
    ref = alt = None; label = None
    for r in row[2:-1]:
        s = r.strip()
        if len(s) == 1 and s in "ACGTacgt":
            if ref is None: ref = s.upper()
            elif alt is None: alt = s.upper()
        elif s in ("0","1") and label is None:
            label = int(s)
    if ref is None or alt is None or label is None: return None
    return {'chrom':chrom,'pos':pos,'ref':ref,'alt':alt,'label':label}

def build_window(genome, chrom, pos, ref, alt, window=VARIANT_WINDOW_BP):
    half = window // 2
    seq = genome.fetch(chrom, pos - half, pos + half)
    if seq is None or len(seq) < window: return None, None
    center = half
    if seq[center] != ref:
        # try off-by-one
        for off in (1, -1):
            seq2 = genome.fetch(chrom, pos - half + off, pos + half + off)
            if seq2 and len(seq2) >= window and seq2[half] == ref:
                seq = seq2; break
        else:
            return None, None
    return seq, seq[:half] + alt + seq[half+1:]

def mean_pool(h): return h.mean(axis=1).astype(np.float32)

def cosine_distance(a, b):
    a = a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12)
    b = b / (np.linalg.norm(b, axis=-1, keepdims=True) + 1e-12)
    return 1.0 - (a * b).sum(axis=-1)

def run_one(model_name, task, smoke=False):
    print(f"\n{'='*60}\nPHASE 1: {model_name} / {task} (smoke={smoke})\n{'='*60}")
    t0 = time.time()
    fasta = TASK_GENOME[task]
    genome = GenomeReader(fasta)
    max_per_split = {'train':50,'valid':20,'test':50} if smoke else None
    bed, _ = load_bed_with_splits(task, max_per_split=max_per_split)
    triples = []; skipped = 0
    for row in tqdm(bed['test'], desc="parse"):
        rec = parse_variant(row)
        if rec is None: skipped += 1; continue
        rs, alt_s = build_window(genome, rec['chrom'], rec['pos'], rec['ref'], rec['alt'])
        if rs is None: skipped += 1; continue
        triples.append((rs, alt_s, rec['label']))
    print(f"[data] n={len(triples)} skipped={skipped}")
    if len(triples) < 20:
        print("!! too few"); return None
    model = get_model_wrapper(model_name)
    refs = [t[0] for t in triples]; alts = [t[1] for t in triples]
    labels = np.array([t[2] for t in triples])
    bs = 4 if model_name == "nt500m" else 8
    print(f"[encode] {len(refs)*2} sequences")
    ref_h = model.encode(refs, batch_size=bs, max_len=VARIANT_WINDOW_BP)
    alt_h = model.encode(alts, batch_size=bs, max_len=VARIANT_WINDOW_BP)
    scores = cosine_distance(mean_pool(ref_h), mean_pool(alt_h))
    m = binary_metrics(labels, scores)
    m.update({'n_test':int(len(triples)),'n_skipped':int(skipped),
              'elapsed_s':round(time.time()-t0,1),
              'model':model_name,'task':task,'window_bp':VARIANT_WINDOW_BP})
    out = os.path.join(RESULTS, f"phase1_{model_name}_{task}.json")
    with open(out,'w') as f: json.dump(m, f, indent=2)
    print(f"[result] AUC={m['auc']:.4f} AP={m['ap']:.4f} n={m['n_test']} -> {out}")
    # cleanup
    del model; torch.cuda.empty_cache()
    return m

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["fdm","nt500m","hyenadna"])
    p.add_argument("--task")
    p.add_argument("--all", action="store_true")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if a.smoke:
        run_one("hyenadna","variant_effects_disease", smoke=True)
        print(">> PHASE 1 SMOKE DONE <<"); return
    tasks = ["variant_effects_disease","variant_effects_expression"]
    models = ["fdm","nt500m","hyenadna"]
    if a.all:
        results = {}
        for m in models:
            for t in tasks:
                try: results[f"{m}_{t}"] = run_one(m, t)
                except Exception as e:
                    import traceback; traceback.print_exc()
                    results[f"{m}_{t}"] = {"error":str(e)}
        with open(os.path.join(RESULTS,"phase1_summary.json"),'w') as f:
            json.dump(results, f, indent=2)
        print("\n=== PHASE 1 SUMMARY ===")
        print(f"{'model':12} {'task':32} {'AUC':>8} {'AP':>8}")
        for k,v in results.items():
            if v and 'auc' in v:
                print(f"{v['model']:12} {v['task']:32} {v['auc']:>8.4f} {v['ap']:>8.4f}")
            else: print(f"{k} ERR")
    else:
        run_one(a.model, a.task)

if __name__ == "__main__": main()
