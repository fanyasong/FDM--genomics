#!/usr/bin/env python3
"""Run 8b: Replicate ancestry GC-stratification on chr10.
If chr22 (max CV=0.033) replicates on chr10 with similar CV,
ancestry-invariance is established beyond a single chromosome.
"""
import json, gzip, time, sys
from pathlib import Path
import numpy as np

OUT_DIR = Path('/root/autodl-fs/paper2_data/rerun')
OUT_JSON = OUT_DIR / 'ancestry_gc_stratified_chr10_v8b.json'
OUT_TXT  = OUT_DIR / 'ancestry_gc_stratified_chr10_v8b_summary.txt'

GNOMAD_VCF = Path('/root/autodl-fs/gnomad/gnomad_v3.1.2_chr10.vcf.bgz')
HG38_DIR = Path('/root/autodl-fs/FDM-v2/data/hg38_v2')
ATLAS_DIR = Path('/root/autodl-fs/atlas')

CHROM = 'chr10'
POPULATIONS = ['afr','amr','asj','eas','fin','nfe','sas','mid']
GC_BINS = [(0.30,0.45),(0.45,0.55),(0.55,0.70)]
GC_BIN_LABELS = ['low_GC(30-45)','mid_GC(45-55)','high_GC(55-70)']
WIN = 200
TOP_PCT = 99.0
SIG_IDX = 0
LAYER_IDX = 3
SEED = 42
AF_BENIGN_THRESH = 0.01

def log(m): print(f'[{time.strftime("%H:%M:%S")}] {m}', flush=True)

def load_seq():
    fa = HG38_DIR / f'{CHROM}.fa.gz'
    with gzip.open(fa,'rt') as f:
        return ''.join(l.strip() for l in f if not l.startswith('>')).upper()

def load_atlas_signal():
    cands = list(ATLAS_DIR.glob(f'V5_LARGE*ALL_SIGNALS*{CHROM}_*.npz'))
    if not cands: return None, None
    f = cands[0]
    d = np.load(f)
    return d['signal'][SIG_IDX, LAYER_IDX].astype(np.float32), f.name

def gc_window(seq, center, window=WIN):
    half = window // 2
    s = seq[max(0,center-half):min(len(seq),center+half)]
    n = len(s) - s.count('N')
    return (s.count('G')+s.count('C'))/n if n > 0 else None

def parse_pop_afs(info):
    afs = {}
    for kv in info.split(';'):
        if '=' not in kv: continue
        key, val = kv.split('=', 1)
        for pop in POPULATIONS:
            if key == f'AF_{pop}':
                try: afs[pop] = float(val)
                except: pass
                break
    return afs

def main():
    log('='*70); log('Run 8b: chr10 ancestry replication'); log('='*70)
    
    seq = load_seq()
    log(f'Seq: {len(seq)/1e6:.1f} Mb')
    v5, atlas_name = load_atlas_signal()
    if v5 is None:
        log('No chr10 atlas! Abort.'); sys.exit(1)
    log(f'Atlas: {atlas_name}')
    
    if len(v5) != len(seq):
        L = min(len(v5), len(seq))
        v5 = v5[:L]; seq = seq[:L]
    
    log(f'Parsing chr10 gnomAD VCF (~38GB, may take 60-90 min)...')
    chrom_no = CHROM.replace('chr','')
    variants = []
    n_lines = 0; t_start = time.time()
    
    try:
        with gzip.open(GNOMAD_VCF,'rt') as f:
            for line in f:
                if line.startswith('#'): continue
                n_lines += 1
                if n_lines % 500000 == 0:
                    log(f'  ...{n_lines:,} lines, kept {len(variants):,} ({(time.time()-t_start)/60:.1f} min)')
                fld = line.rstrip().split('\t')
                if len(fld) < 8: continue
                if fld[0] != chrom_no and fld[0] != CHROM: continue
                try: pos = int(fld[1]) - 1
                except: continue
                afs = parse_pop_afs(fld[7])
                if len(afs) < 4: continue
                half = WIN // 2
                s = max(0, pos-half); e = min(len(v5), pos+half)
                if s >= e: continue
                v5_score = float(v5[s:e].mean())
                gc = gc_window(seq, pos, WIN)
                if gc is None: continue
                variants.append({'pos':pos, 'v5':v5_score, 'gc':gc, 'afs':afs})
    except (EOFError, OSError) as e:
        log(f'  TRUNCATED at line {n_lines:,}: {e}')
        log(f'  Proceeding with {len(variants):,} variants')
    
    log(f'Total: {len(variants):,} variants')
    if len(variants) < 100000:
        log('Too few variants'); sys.exit(1)
    
    log('Computing GC-stratified enrichment...')
    results = {}
    for (lo, hi), label in zip(GC_BINS, GC_BIN_LABELS):
        bin_v = [v for v in variants if lo <= v['gc'] < hi]
        if len(bin_v) < 1000:
            results[label] = None; continue
        scores = np.array([v['v5'] for v in bin_v])
        thresh = np.percentile(scores, TOP_PCT)
        overall_top_frac = (scores >= thresh).mean()
        log(f'  {label}: n={len(bin_v):,}')
        bin_res = {'n_variants':len(bin_v), 'gc_range':[lo,hi],
                   'v5_threshold':float(thresh), 'overall_top_frac':float(overall_top_frac),
                   'populations':{}}
        per_pop_folds = []
        for pop in POPULATIONS:
            benign_v = [v for v in bin_v if v['afs'].get(pop, 0) >= AF_BENIGN_THRESH]
            n_b = len(benign_v)
            if n_b < 50:
                bin_res['populations'][pop] = {'n_benign':n_b, 'fold':None}
                continue
            n_top = sum(1 for v in benign_v if v['v5'] >= thresh)
            fold = (n_top/n_b) / max(overall_top_frac, 1e-9)
            bin_res['populations'][pop] = {'n_benign':n_b, 'n_top':n_top, 'fold':float(fold)}
            per_pop_folds.append(fold)
            log(f'    {pop}: n_benign={n_b}, fold={fold:.3f}')
        if len(per_pop_folds) >= 4:
            arr = np.array(per_pop_folds)
            bin_res['cross_pop_mean'] = float(arr.mean())
            bin_res['cross_pop_std'] = float(arr.std())
            bin_res['cross_pop_cv'] = float(arr.std() / max(arr.mean(), 1e-9))
            log(f'  -> {label} CV = {bin_res["cross_pop_cv"]:.3f}')
        results[label] = bin_res
    
    output = {
        'method': 'chr10 ancestry GC-stratification (replication of chr22 finding)',
        'config': {'chrom':CHROM,'window_bp':WIN,'top_pct':TOP_PCT,
                   'sig_idx':SIG_IDX,'layer_idx':LAYER_IDX,'seed':SEED},
        'n_variants_total': len(variants),
        'n_lines_parsed': n_lines,
        'results': results,
    }
    with open(OUT_JSON,'w') as f: json.dump(output, f, indent=2)
    
    cvs = [r['cross_pop_cv'] for r in results.values() if r and 'cross_pop_cv' in r]
    
    with open(OUT_TXT,'w') as f:
        f.write('='*70 + '\nchr10 ancestry replication\n' + '='*70 + '\n\n')
        f.write(f'Total: {len(variants):,} variants\n\n')
        for label in GC_BIN_LABELS:
            r = results.get(label)
            if r is None: continue
            f.write(f'\n--- {label} (n={r["n_variants"]:,}) ---\n')
            for pop in POPULATIONS:
                pd = r['populations'].get(pop, {})
                if pd.get('fold') is None:
                    f.write(f'  {pop}: n={pd.get("n_benign",0)}, fold=--\n')
                else:
                    f.write(f'  {pop}: n={pd["n_benign"]}, fold={pd["fold"]:.3f}\n')
            if 'cross_pop_cv' in r:
                f.write(f'  CV: {r["cross_pop_cv"]:.3f}\n')
        f.write(f'\n=== chr10 vs chr22 comparison ===\n')
        f.write(f'  chr22 max CV: 0.033 (from v8b)\n')
        if cvs:
            f.write(f'  chr10 max CV: {max(cvs):.3f}\n')
            if max(cvs) < 0.05:
                f.write(f'  -> REPLICATED: ancestry-invariance holds on chr10\n')
                f.write(f'  -> NM-grade finding: V5 is ancestry-fair across chromosomes\n')
            elif max(cvs) < 0.10:
                f.write(f'  -> PARTIAL replication\n')
            else:
                f.write(f'  -> FAILED replication: chr22 may be special\n')
        f.write('='*70 + '\n')
    log(f'JSON: {OUT_JSON}\nTXT: {OUT_TXT}')

if __name__ == '__main__':
    main()
