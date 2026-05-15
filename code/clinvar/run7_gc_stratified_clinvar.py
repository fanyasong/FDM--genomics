#!/usr/bin/env python3
"""
Run 7: GC-STRATIFIED CLINVAR ENRICHMENT
Tests whether ClinVar Benign/Path enrichment persists within GC% bins.
References:
  - Cochran 1954 Biometrics; Mantel & Haenszel 1959 (CMH stratified test)
  - Efron & Tibshirani 1993 (bootstrap CI)
"""
import json, os, sys, gzip, time
from pathlib import Path
import numpy as np
from collections import defaultdict
from scipy.stats import fisher_exact

OUT_DIR = Path('/root/autodl-fs/paper2_data/rerun')
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / 'gc_stratified_clinvar.json'
OUT_TXT  = OUT_DIR / 'gc_stratified_clinvar_summary.txt'

CLINVAR_VCF = Path('/root/autodl-fs/clinvar.vcf.gz')
HG38_DIRS = [Path('/root/autodl-fs/FDM-v2/data/hg38_v2'),
             Path('/root/autodl-fs/cross_life/hg38_v2')]
ATLAS_DIRS = [Path('/root/autodl-fs/atlas'), Path('/autodl-fs/data/atlas')]

CHROMS = [f'chr{i}' for i in range(10,23)]
GC_BINS = [(0.30,0.40),(0.40,0.50),(0.50,0.60),(0.60,0.70),(0.70,0.80)]
GC_BIN_LABELS = ['30-40%','40-50%','50-60%','60-70%','70-80%']
CLASSES = ['Pathogenic','Likely_pathogenic','VUS','Likely_benign','Benign']
CLASS_MAP = {
    'Pathogenic':'Pathogenic','Likely_pathogenic':'Likely_pathogenic',
    'Uncertain_significance':'VUS',
    'Conflicting_classifications_of_pathogenicity':'VUS',
    'Conflicting_interpretations_of_pathogenicity':'VUS',
    'Likely_benign':'Likely_benign','Benign':'Benign',
}
WIN = 200; TOP_PCT = 99.0; N_BOOTSTRAP = 1000; N_PERMUTATION = 5000; SEED = 42

def log(m): print(f'[{time.strftime("%H:%M:%S")}] {m}', flush=True)

def parse_clinsig(info):
    for kv in info.split(';'):
        if kv.startswith('CLNSIG='):
            return CLASS_MAP.get(kv[7:].split(',')[0].split('|')[0], None)
    return None

def load_chrom_seq(chrom):
    for d in HG38_DIRS:
        fa = d / f'{chrom}.fa.gz'
        if fa.exists():
            with gzip.open(fa,'rt') as f:
                seq = ''.join(l.strip() for l in f if not l.startswith('>'))
            return seq.upper()
    return None

def load_v5_atlas(chrom):
    for d in ATLAS_DIRS:
        if not d.exists(): continue
        cands = list(d.glob(f'V5_LARGE*{chrom}_*.npz')) + list(d.glob(f'*V5*{chrom}*.npz'))
        for cand in cands:
            try:
                data = np.load(cand)
                for key in data.keys():
                    arr = data[key]
                    if arr.ndim == 1 and arr.shape[0] > 1e6:
                        log(f'    atlas {cand.name}/{key} ({arr.shape[0]/1e6:.1f}M)')
                        return arr.astype(np.float32)
                    elif arr.ndim == 2 and arr.shape[0] > 1e6:
                        log(f'    atlas {cand.name}/{key} (2D summed)')
                        return arr.sum(axis=1).astype(np.float32)
            except Exception as e:
                log(f'    skip {cand.name}: {e}')
    return None

def gc_window(seq, center, window=WIN):
    half = window//2; L = len(seq)
    s = seq[max(0,center-half):min(L,center+half)]
    n = len(s)-s.count('N')
    return (s.count('G')+s.count('C'))/n if n>0 else None

def process_chromosome(chrom):
    log(f'-- {chrom} --')
    seq = load_chrom_seq(chrom)
    if seq is None: log(f'  no seq'); return []
    log(f'  Seq: {len(seq)/1e6:.1f}Mb')
    v5 = load_v5_atlas(chrom)
    if v5 is None: log(f'  no atlas'); return []
    
    chrom_no = chrom.replace('chr','')
    variants = []
    with gzip.open(CLINVAR_VCF,'rt') as f:
        for line in f:
            if line.startswith('#'): continue
            fld = line.rstrip().split('\t')
            if len(fld) < 8: continue
            if fld[0] != chrom_no and fld[0] != chrom: continue
            try: pos = int(fld[1]) - 1
            except: continue
            cls = parse_clinsig(fld[7])
            if cls is None: continue
            half = WIN//2
            s = max(0,pos-half); e = min(len(v5),pos+half)
            v5_score = float(v5[s:e].mean())
            gc = gc_window(seq, pos, WIN)
            if gc is None: continue
            variants.append({'chrom':chrom,'pos':pos,'class':cls,
                             'v5_score':v5_score,'gc':gc})
    log(f'  Parsed {len(variants)} variants')
    return variants

def stratified_enrichment(variants):
    out = {}
    for (lo,hi),label in zip(GC_BINS,GC_BIN_LABELS):
        bv = [v for v in variants if lo<=v['gc']<hi]
        if len(bv) < 100:
            log(f'  bin {label}: only {len(bv)} — skip'); out[label]=None; continue
        scores = np.array([v['v5_score'] for v in bv])
        thresh = np.percentile(scores, TOP_PCT)
        in_top = scores >= thresh
        top_frac = in_top.sum()/len(bv)
        bin_res = {'n_variants':len(bv),'gc_range':[lo,hi],
                   'v5_threshold':float(thresh),'overall_top_frac':float(top_frac),
                   'classes':{}}
        for cls in CLASSES:
            cv = [v for v in bv if v['class']==cls]
            n = len(cv)
            if n==0: continue
            n_top = sum(1 for v in cv if v['v5_score']>=thresh)
            fold = (n_top/n)/max(top_frac,1e-9)
            a = n_top; b = n - n_top
            c = in_top.sum() - n_top
            d = (len(bv) - in_top.sum()) - b
            try: or_v,p = fisher_exact([[a,b],[c,d]])
            except: or_v,p = np.nan, 1.0
            bin_res['classes'][cls] = {'n_total':int(n),'n_top':int(n_top),
                                       'fold':float(fold),'or':float(or_v),'p':float(p)}
        out[label] = bin_res
    return out

def bootstrap_ci(variants, n_boot=N_BOOTSTRAP, seed=SEED):
    log(f'  Bootstrap CI ({n_boot}x)...')
    rng = np.random.default_rng(seed)
    boot_folds = defaultdict(lambda: defaultdict(list))
    for b in range(n_boot):
        idx = rng.integers(0,len(variants),len(variants))
        bv_full = [variants[i] for i in idx]
        for (lo,hi),label in zip(GC_BINS,GC_BIN_LABELS):
            bv = [v for v in bv_full if lo<=v['gc']<hi]
            if len(bv) < 100: continue
            scores = np.array([v['v5_score'] for v in bv])
            thresh = np.percentile(scores,TOP_PCT)
            top_frac = (scores>=thresh).sum()/len(bv)
            for cls in CLASSES:
                cv = [v for v in bv if v['class']==cls]
                if not cv: continue
                n_top = sum(1 for v in cv if v['v5_score']>=thresh)
                fold = (n_top/len(cv))/max(top_frac,1e-9)
                boot_folds[label][cls].append(fold)
        if (b+1)%200==0: log(f'    {b+1}/{n_boot}')
    ci = {}
    for label in GC_BIN_LABELS:
        ci[label] = {}
        for cls in CLASSES:
            f = np.array(boot_folds[label].get(cls,[]))
            if len(f)>50:
                ci[label][cls] = {'mean_fold':float(f.mean()),
                                  'ci_95':[float(np.percentile(f,2.5)),float(np.percentile(f,97.5))]}
    return ci

def cmh_pooled_or(strat):
    cmh = {}
    for cls in CLASSES:
        tables = []
        for label in GC_BIN_LABELS:
            bd = strat.get(label)
            if bd is None or cls not in bd['classes']: continue
            cd = bd['classes'][cls]
            n_total = bd['n_variants']
            n_top = int(round(bd['overall_top_frac'] * n_total))
            a = cd['n_top']; b = cd['n_total'] - cd['n_top']
            c = n_top - cd['n_top']; d = (n_total-n_top)-b
            if min(a,b,c,d)>=0 and (a+b+c+d)>0:
                tables.append((a,b,c,d,a+b+c+d))
        if not tables: continue
        num = sum(a*d/N for a,b,c,d,N in tables)
        den = sum(b*c/N for a,b,c,d,N in tables)
        cmh[cls] = {'cmh_or':float(num/den) if den>0 else float('nan'),
                    'n_strata':len(tables)}
    return cmh

def main():
    log('='*70); log('Run 7: GC-Stratified ClinVar'); log('='*70)
    all_v = []; per_chrom = {}
    for chrom in CHROMS:
        try:
            v = process_chromosome(chrom)
            all_v.extend(v); per_chrom[chrom] = len(v)
        except Exception as e:
            log(f'{chrom} FAILED: {e}'); per_chrom[chrom] = 0
    if not all_v:
        log('No variants — check paths'); sys.exit(1)
    log(f'Total: {len(all_v)} variants')
    
    log('Stratified enrichment...')
    strat = stratified_enrichment(all_v)
    ci = bootstrap_ci(all_v)
    cmh = cmh_pooled_or(strat)
    
    output = {
        'method':'GC-stratified ClinVar enrichment + bootstrap CI + CMH',
        'config':{'chromosomes':CHROMS,'window_bp':WIN,'top_pct':TOP_PCT,
                  'gc_bins':GC_BIN_LABELS,'n_bootstrap':N_BOOTSTRAP,'classes':CLASSES,'seed':SEED},
        'references':['Cochran 1954; Mantel&Haenszel 1959','Efron&Tibshirani 1993'],
        'n_variants_total':len(all_v),'per_chrom_count':per_chrom,
        'stratified':strat,'bootstrap_ci':ci,'cmh_pooled_or':cmh,
    }
    with open(OUT_JSON,'w') as f: json.dump(output,f,indent=2)
    
    with open(OUT_TXT,'w') as f:
        f.write('='*70+'\nGC-Stratified ClinVar Enrichment\n'+'='*70+'\n\n')
        f.write(f'Total variants: {len(all_v):,}\n')
        f.write(f'Chromosomes: {", ".join(CHROMS)}\n\n')
        f.write(f'{"GCbin":<10}{"Class":<22}{"n":<10}{"fold":<10}{"95%CI":<22}{"p":<12}\n')
        f.write('-'*100+'\n')
        for label in GC_BIN_LABELS:
            bd = strat.get(label)
            if bd is None: continue
            for cls in CLASSES:
                if cls not in bd['classes']: continue
                cd = bd['classes'][cls]
                cid = ci.get(label,{}).get(cls,{})
                cs = f'[{cid["ci_95"][0]:.2f},{cid["ci_95"][1]:.2f}]' if 'ci_95' in cid else '—'
                f.write(f'{label:<10}{cls:<22}{cd["n_total"]:<10,}{cd["fold"]:<10.3f}{cs:<22}{cd["p"]:<12.3g}\n')
            f.write('\n')
        f.write('CMH pooled OR (GC-controlled):\n')
        for cls in CLASSES:
            if cls in cmh:
                f.write(f'  {cls:<22} CMH OR = {cmh[cls]["cmh_or"]:.3f} (n_strata={cmh[cls]["n_strata"]})\n')
        f.write('\n'+'='*70+'\nDECISION:\n')
        bo = cmh.get('Benign',{}).get('cmh_or', float('nan'))
        po = cmh.get('Pathogenic',{}).get('cmh_or', float('nan'))
        if bo == bo and po == po:
            if bo > 1.05 and po < 0.7:
                f.write(f'  ✅ Benign CMH OR={bo:.2f}>1.05, Path CMH OR={po:.2f}<0.7\n')
                f.write(f'  ✅ ClinVar enrichment SURVIVES GC stratification\n')
            elif 0.95 < bo < 1.05 and 0.85 < po < 1.15:
                f.write(f'  ❌ Benign CMH OR={bo:.2f}, Path CMH OR={po:.2f}\n')
                f.write(f'  ❌ V5 ≈ GC tracker — major reframe needed\n')
            else:
                f.write(f'  ⚠️ Benign CMH OR={bo:.2f}, Path CMH OR={po:.2f}\n')
                f.write(f'  ⚠️ Partial signal — careful framing\n')
        f.write('='*70+'\n')
    log(f'DONE\nJSON: {OUT_JSON}\nTXT: {OUT_TXT}')

if __name__ == '__main__':
    main()
