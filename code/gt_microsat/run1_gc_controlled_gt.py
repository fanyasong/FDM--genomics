#!/usr/bin/env python3
"""
Run 1: GC-CONTROLLED CROSS-SPECIES GT-MICROSATELLITE ENRICHMENT
The critical experiment that decides whether the universal-motif story holds.
References:
  - Schmidt et al. 2010 Science (GC-matched controls)
  - Sawaya et al. 2013 PLoS ONE (GT microsatellite definition)
  - Phipson & Smyth 2010 SAGMB (permutation test)
"""
import json, os, gzip, sys, time, glob
from pathlib import Path
import numpy as np
from collections import defaultdict

CROSS_LIFE = Path('/root/autodl-fs/cross_life')
ATLAS_DIRS = [Path('/root/autodl-fs/atlas'), Path('/autodl-fs/data/atlas')]
OUT_DIR    = Path('/root/autodl-fs/paper2_data/rerun')
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON   = OUT_DIR / 'gc_controlled_gt.json'
OUT_TXT    = OUT_DIR / 'gc_controlled_gt_summary.txt'

SPECIES = [
    ('hg38','Mammal','Homo_sapiens'),('panTro6','Mammal','Pan_troglodytes'),
    ('gorGor6','Mammal','Gorilla_gorilla'),('rheMac10','Mammal','Macaca_mulatta'),
    ('calJac4','Mammal','Callithrix_jacchus'),('mm39','Mammal','Mus_musculus'),
    ('rn7','Mammal','Rattus_norvegicus'),('bosTau9','Mammal','Bos_taurus'),
    ('susScr11','Mammal','Sus_scrofa'),('capHir1','Mammal','Capra_hircus'),
    ('oviAri4','Mammal','Ovis_aries'),('equCab3','Mammal','Equus_caballus'),
    ('canFam6','Mammal','Canis_familiaris'),('felCat9','Mammal','Felis_catus'),
    ('oryCun2','Mammal','Oryctolagus_cuniculus'),('monDom5','Mammal','Monodelphis_domestica'),
    ('galGal6','OtherVert','Gallus_gallus'),('anoCar2','OtherVert','Anolis_carolinensis'),
    ('xenTro10','OtherVert','Xenopus_tropicalis'),('danRer11','OtherVert','Danio_rerio'),
    ('dm6','Invert','Drosophila_melanogaster'),('ce11','Invert','Caenorhabditis_elegans'),
    ('sacCer3','Invert','Saccharomyces_cerevisiae'),
]

N_PEAKS_PER_SPECIES = 5000
PEAK_LENGTH_BP      = 50
N_CONTROLS_PER_PEAK = 50
GC_TOLERANCE        = 0.02
N_BOOTSTRAP         = 1000
N_PERMUTATION       = 5000
MIN_GT_REPEATS      = 6
RANDOM_SEED         = 42

def log(m): print(f'[{time.strftime("%H:%M:%S")}] {m}', flush=True)

def gc_content(seq):
    seq = seq.upper()
    n = len(seq) - seq.count('N')
    return (seq.count('G') + seq.count('C')) / max(n,1)

def count_gt_tracts(seq, min_repeats=MIN_GT_REPEATS):
    seq = seq.upper(); count = 0; L = len(seq)
    for motif in ['GT','CA']:
        i = 0
        while i < L - 2*min_repeats:
            if seq[i:i+2] == motif:
                j = i
                while j < L-1 and seq[j:j+2] == motif:
                    j += 2
                if (j-i)//2 >= min_repeats:
                    count += 1; i = j
                else:
                    i += 2
            else:
                i += 1
    return count

def load_genome(species_id):
    for d in [CROSS_LIFE/f'{species_id}_v2', CROSS_LIFE/species_id, CROSS_LIFE/f'{species_id}_ncbi']:
        if d.exists() and any(d.glob('*.fa.gz')):
            sp_dir = d; break
    else:
        return None
    genome = {}
    for fa in sorted(sp_dir.glob('*.fa.gz')):
        chrom = fa.name.replace('.fa.gz','')
        try:
            with gzip.open(fa,'rt') as f:
                seq = ''.join(l.strip() for l in f if not l.startswith('>')).upper()
            if len(seq) > 100000:
                genome[chrom] = seq
        except Exception as e:
            log(f'  WARN skip {fa.name}: {e}')
    return genome if genome else None

def find_v5_peaks(species_id, n_peaks=N_PEAKS_PER_SPECIES):
    cands = []
    for atlas_dir in ATLAS_DIRS:
        if atlas_dir.exists():
            cands += list(atlas_dir.glob(f'*{species_id}*.npz'))
            cands += list(atlas_dir.glob(f'V5_LARGE*{species_id}*.npz'))
    if not cands: return None
    log(f'  Found {len(cands)} atlas file(s)')
    peaks = []
    for cand in cands:
        try:
            data = np.load(cand)
            for key in data.keys():
                arr = data[key]
                if arr.ndim == 1 and len(arr) > 1000 and ('signal' in key.lower() or 'norm' in key.lower() or 'eff' in key.lower()):
                    thresh = np.percentile(arr, 99)
                    top_pos = np.where(arr >= thresh)[0]
                    if len(top_pos) > n_peaks:
                        top_pos = np.random.default_rng(RANDOM_SEED).choice(top_pos, n_peaks, replace=False)
                    chrom = 'unknown'
                    for c in cand.name.split('_'):
                        if c.startswith('chr'):
                            chrom = c.split('.')[0]; break
                    for p in top_pos:
                        peaks.append((chrom, int(p), float(arr[p])))
                    if len(peaks) >= n_peaks*2: break
            if len(peaks) >= n_peaks*2: break
        except Exception as e:
            log(f'    skip {cand.name}: {e}')
    if peaks:
        peaks.sort(key=lambda x: -x[2])
        return peaks[:n_peaks]
    return None

def extract_peak_sequences(genome, peaks, length=PEAK_LENGTH_BP):
    half = length // 2
    seqs = []
    for chrom, center, _ in peaks:
        if chrom not in genome: continue
        L = len(genome[chrom])
        start = max(0, center-half); end = min(L, center+half)
        if end - start < length//2: continue
        seq = genome[chrom][start:end]
        if seq.count('N') > length//4: continue
        seqs.append(seq)
    return seqs

def random_peaks(genome, n=N_PEAKS_PER_SPECIES, length=PEAK_LENGTH_BP, seed=42):
    rng = np.random.default_rng(seed)
    chroms = [c for c,s in genome.items() if len(s)>1e6] or list(genome.keys())
    chrom_lens = [len(genome[c]) for c in chroms]
    total = sum(chrom_lens); weights = [l/total for l in chrom_lens]
    half = length//2; seqs = []; attempts = 0
    while len(seqs) < n and attempts < n*5:
        attempts += 1
        chrom = rng.choice(chroms, p=weights)
        L = len(genome[chrom])
        center = int(rng.integers(half, L-half))
        seq = genome[chrom][center-half:center+half]
        if seq.count('N') > length//4: continue
        seqs.append(seq)
    return seqs

def build_genome_pool(genome, length=PEAK_LENGTH_BP, n_pool=200000, seed=43):
    rng = np.random.default_rng(seed)
    chroms = [c for c,s in genome.items() if len(s)>1e6] or list(genome.keys())
    chrom_lens = [len(genome[c]) for c in chroms]
    total = sum(chrom_lens); weights = [l/total for l in chrom_lens]
    half = length//2; pool = []; attempts = 0
    while len(pool) < n_pool and attempts < n_pool*3:
        attempts += 1
        chrom = rng.choice(chroms, p=weights)
        L = len(genome[chrom])
        center = int(rng.integers(half, L-half))
        seq = genome[chrom][center-half:center+half]
        if seq.count('N') > length//4: continue
        pool.append((gc_content(seq), count_gt_tracts(seq)))
    return np.array(pool)

def gc_matched_controls(pool, target_gc, n_controls=N_CONTROLS_PER_PEAK, tolerance=GC_TOLERANCE, rng=None):
    if rng is None: rng = np.random.default_rng()
    pool_gc = pool[:,0]; pool_gt = pool[:,1]
    mask = np.abs(pool_gc - target_gc) < tolerance
    cand = pool_gt[mask]
    if len(cand) < 5:
        mask = np.abs(pool_gc - target_gc) < tolerance*2
        cand = pool_gt[mask]
    if len(cand) == 0: return np.array([])
    return rng.choice(cand, min(n_controls,len(cand)), replace=False)

def analyse_species(species_id, group, full_name):
    log(f'== {species_id} ({group}) ==')
    genome = load_genome(species_id)
    if genome is None:
        log(f'  SKIP: no genome'); return None
    log(f'  Loaded {len(genome)} chr, {sum(len(s) for s in genome.values())/1e6:.1f} Mb')
    
    v5_peaks = find_v5_peaks(species_id)
    if v5_peaks is None:
        log(f'  No V5 atlas → using random regions as proxy (sanity check: should give ratio≈1)')
        peak_source = 'random_proxy'
        peak_seqs = random_peaks(genome, n=N_PEAKS_PER_SPECIES, seed=RANDOM_SEED)
    else:
        log(f'  Using V5 atlas: {len(v5_peaks)} peaks')
        peak_source = 'v5_atlas'
        peak_seqs = extract_peak_sequences(genome, v5_peaks)
        if not peak_seqs:
            peak_source = 'random_proxy'
            peak_seqs = random_peaks(genome, n=N_PEAKS_PER_SPECIES, seed=RANDOM_SEED)
    
    if len(peak_seqs) < 100:
        log(f'  ABORT: too few ({len(peak_seqs)})'); return None
    
    log(f'  Peak GT counts...')
    peak_gt = np.array([count_gt_tracts(s) for s in peak_seqs])
    peak_gc = np.array([gc_content(s) for s in peak_seqs])
    log(f'    Peak GT mean={peak_gt.mean():.3f}, GC mean={peak_gc.mean():.3f}')
    
    log(f'  Building genome pool (200K)...')
    pool = build_genome_pool(genome, n_pool=200000, seed=RANDOM_SEED+1)
    log(f'    Pool GT={pool[:,1].mean():.3f}, GC={pool[:,0].mean():.3f}')
    uncontrolled_bg = pool[:,1].mean()
    
    log(f'  GC-matched controls...')
    rng = np.random.default_rng(RANDOM_SEED+2)
    matched = []
    for i, gc_t in enumerate(peak_gc):
        c = gc_matched_controls(pool, gc_t, rng=rng)
        matched.append(c.mean() if len(c)>0 else np.nan)
        if (i+1)%1000 == 0: log(f'    {i+1}/{len(peak_gc)}')
    matched = np.array(matched)
    
    valid = ~np.isnan(matched)
    pgt = peak_gt[valid]; pgc = peak_gc[valid]; mgt = matched[valid]
    log(f'    Valid: {valid.sum()}/{len(peak_gt)}')
    
    uncontrolled_ratio = pgt.mean() / max(uncontrolled_bg,1e-9)
    gc_controlled_ratio = pgt.mean() / max(mgt.mean(),1e-9)
    log(f'  Uncontrolled: {uncontrolled_ratio:.3f}×')
    log(f'  GC-controlled: {gc_controlled_ratio:.3f}× ★')
    
    log(f'  Bootstrap...')
    boot = []; rng_b = np.random.default_rng(RANDOM_SEED+3); n = len(pgt)
    for _ in range(N_BOOTSTRAP):
        idx = rng_b.integers(0,n,n)
        r = pgt[idx].mean() / max(mgt[idx].mean(),1e-9)
        boot.append(r)
    ci_low, ci_high = np.percentile(boot,[2.5,97.5])
    log(f'    CI: [{ci_low:.3f}, {ci_high:.3f}]')
    
    log(f'  Permutation...')
    obs_diff = pgt.mean() - mgt.mean()
    rng_p = np.random.default_rng(RANDOM_SEED+4)
    pooled = np.concatenate([pgt, mgt]); n_p = len(pgt)
    perm_diffs = []
    for _ in range(N_PERMUTATION):
        rng_p.shuffle(pooled)
        perm_diffs.append(pooled[:n_p].mean() - pooled[n_p:].mean())
    p_value = (np.sum(np.array(perm_diffs)>=obs_diff)+1)/(N_PERMUTATION+1)
    log(f'    p={p_value:.4g}')
    
    return {
        'species_id':species_id,'group':group,'full_name':full_name,
        'peak_source':peak_source,'n_peaks_used':int(valid.sum()),
        'peak_gt_mean':float(pgt.mean()),'peak_gc_mean':float(pgc.mean()),
        'uncontrolled_bg_gt_mean':float(uncontrolled_bg),
        'gc_matched_bg_gt_mean':float(mgt.mean()),
        'uncontrolled_enrichment_ratio':float(uncontrolled_ratio),
        'gc_controlled_enrichment_ratio':float(gc_controlled_ratio),
        'bootstrap_ci_95':[float(ci_low),float(ci_high)],
        'permutation_p_value':float(p_value),'n_chrom_used':int(len(genome)),
    }

def main():
    np.random.seed(RANDOM_SEED)
    log('='*70); log('Run 1: GC-Controlled Cross-Species GT'); log('='*70)
    results = {}; t0 = time.time()
    for sp,grp,fn in SPECIES:
        try:
            r = analyse_species(sp,grp,fn)
            if r: 
                results[sp] = r
                with open(OUT_JSON,'w') as f:
                    json.dump({'partial':True,'results':results},f,indent=2)
        except Exception as e:
            log(f'  FATAL: {e}')
            import traceback; traceback.print_exc()
            results[sp] = {'error':str(e),'group':grp}
    
    by_group = defaultdict(list)
    for sp,r in results.items():
        if 'gc_controlled_enrichment_ratio' in r:
            by_group[r['group']].append(r['gc_controlled_enrichment_ratio'])
    
    summary = {'n_species_analysed':len([r for r in results.values() if 'error' not in r]),
               'group_statistics':{}}
    for grp,ratios in by_group.items():
        ratios = np.array(ratios)
        summary['group_statistics'][grp] = {
            'n':len(ratios),'mean_gc_controlled_ratio':float(ratios.mean()),
            'median_gc_controlled_ratio':float(np.median(ratios)),
            'min':float(ratios.min()),'max':float(ratios.max()),
        }
    
    from scipy.stats import mannwhitneyu
    summary['mann_whitney_tests'] = {}
    if 'Mammal' in by_group and 'OtherVert' in by_group:
        u,p = mannwhitneyu(by_group['Mammal'],by_group['OtherVert'],alternative='greater')
        summary['mann_whitney_tests']['Mammal_vs_OtherVert'] = {'U':float(u),'p_one_sided':float(p)}
    if 'Mammal' in by_group and 'Invert' in by_group:
        u,p = mannwhitneyu(by_group['Mammal'],by_group['Invert'],alternative='greater')
        summary['mann_whitney_tests']['Mammal_vs_Invert'] = {'U':float(u),'p_one_sided':float(p)}
    
    output = {
        'method':'GC-controlled cross-species GT enrichment',
        'config':{'n_peaks_per_species':N_PEAKS_PER_SPECIES,'peak_length_bp':PEAK_LENGTH_BP,
                  'n_controls_per_peak':N_CONTROLS_PER_PEAK,'gc_tolerance':GC_TOLERANCE,
                  'n_bootstrap':N_BOOTSTRAP,'n_permutation':N_PERMUTATION,
                  'min_gt_repeats':MIN_GT_REPEATS,'random_seed':RANDOM_SEED},
        'references':['Schmidt 2010 Science','Sawaya 2013 PLoS ONE','Phipson&Smyth 2010 SAGMB'],
        'partial':False,'results':results,'summary':summary,'elapsed_seconds':time.time()-t0,
    }
    with open(OUT_JSON,'w') as f: json.dump(output,f,indent=2)
    
    with open(OUT_TXT,'w') as f:
        f.write('='*70+'\nGC-Controlled Cross-Species GT Enrichment\n'+'='*70+'\n\n')
        f.write(f'{"Species":<12}{"Group":<12}{"Source":<14}{"PeakGT":<10}{"GCctrl":<10}{"Ratio":<10}{"95%CI":<22}{"p":<10}\n')
        f.write('-'*100+'\n')
        for sp,r in results.items():
            if 'gc_controlled_enrichment_ratio' in r:
                f.write(f'{sp:<12}{r["group"]:<12}{r["peak_source"]:<14}'
                        f'{r["peak_gt_mean"]:<10.3f}{r["gc_matched_bg_gt_mean"]:<10.3f}'
                        f'{r["gc_controlled_enrichment_ratio"]:<10.3f}'
                        f'[{r["bootstrap_ci_95"][0]:.2f},{r["bootstrap_ci_95"][1]:.2f}]    '
                        f'{r["permutation_p_value"]:<10.4g}\n')
        f.write('\nGroup-level:\n')
        for grp,s in summary['group_statistics'].items():
            f.write(f'  {grp}: n={s["n"]}, mean={s["mean_gc_controlled_ratio"]:.3f}, '
                    f'median={s["median_gc_controlled_ratio"]:.3f}, '
                    f'range[{s["min"]:.3f},{s["max"]:.3f}]\n')
        f.write('\nMann-Whitney:\n')
        for name,t in summary['mann_whitney_tests'].items():
            f.write(f'  {name}: U={t["U"]:.0f}, p={t["p_one_sided"]:.4g}\n')
        f.write('\n'+'='*70+'\nDECISION:\n')
        if 'Mammal' in summary['group_statistics']:
            mm = summary['group_statistics']['Mammal']['mean_gc_controlled_ratio']
            if mm > 2.0:
                f.write(f'  ✅ Mammals GC-controlled mean = {mm:.2f} > 2.0 → universal motif HOLDS\n')
            elif mm > 1.2:
                f.write(f'  ⚠️ Mammals GC-controlled mean = {mm:.2f} (1.2-2.0) → weak signal\n')
            else:
                f.write(f'  ❌ Mammals GC-controlled mean = {mm:.2f} < 1.2 → V5 ≈ GC tracker\n')
        f.write('='*70+'\n')
    
    log(f'DONE in {(time.time()-t0)/60:.1f} min')
    log(f'JSON: {OUT_JSON}')
    log(f'TXT: {OUT_TXT}')

if __name__ == '__main__':
    main()
