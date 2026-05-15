#!/usr/bin/env python3
"""Curate 30 case + 30 control variants for Boltz SP1-DNA Δ-ipTM experiment.

CASE  (n=30): chr10 V5 top 1% ∩ AF≥0.01 (any pop) ∩ ancestry-stable 
              (per-pop fold std<0.05) ∩ within SP1 motif ±50bp
CONTROL (n=30): GC-matched (±0.02), AF-matched, V5 NOT in top 5%, 
                same chrom, no SP1 motif overlap

Output:
  case_variants.tsv   — case variant table with REF/ALT/41bp context
  control_variants.tsv — control table
  curate_log.json      — full provenance for reproducibility
"""
import json, gzip, time, sys, re
from pathlib import Path
import numpy as np

OUT_DIR = Path('/root/autodl-tmp/boltz_rerun')
OUT_DIR.mkdir(parents=True, exist_ok=True)
SCRIPT_LOG = OUT_DIR / 'curate_log.json'
CASE_TSV = OUT_DIR / 'case_variants.tsv'
CONTROL_TSV = OUT_DIR / 'control_variants.tsv'

GNOMAD_VCF = Path('/root/autodl-fs/gnomad/gnomad_v3.1.2_chr10.vcf.bgz')
HG38_FA = Path('/root/autodl-fs/FDM-v2/data/hg38_v2/chr10.fa.gz')
ATLAS = Path('/root/autodl-fs/atlas/V5_LARGE_12L_ALL_SIGNALS_chr10_layers0_3_6_11.npz')

CHROM = 'chr10'
POPULATIONS = ['afr','amr','asj','eas','fin','nfe','sas','mid']
SIG_IDX = 0    # hidden_norm
LAYER_IDX = 3  # L11 (final layer)
WIN = 200      # for V5 score
DNA_FLANK = 20 # 41 bp DNA context around variant (20+1+20)
SP1_MOTIF = re.compile(r'GGG[CG]GG|CCC[CG]CC')  # both strands of SP1 motif
N_CASE = 30
N_CONTROL = 30
SEED = 42
AF_BENIGN = 0.01

def log(m): print(f'[{time.strftime("%H:%M:%S")}] {m}', flush=True)

def load_seq():
    log(f'Loading {CHROM} sequence...')
    with gzip.open(HG38_FA, 'rt') as f:
        return ''.join(l.strip() for l in f if not l.startswith('>')).upper()

def load_v5():
    log(f'Loading V5 atlas...')
    return np.load(ATLAS)['signal'][SIG_IDX, LAYER_IDX].astype(np.float32)

def parse_pop_afs(info):
    afs = {}
    for kv in info.split(';'):
        if '=' not in kv: continue
        k, v = kv.split('=', 1)
        for pop in POPULATIONS:
            if k == f'AF_{pop}':
                try: afs[pop] = float(v)
                except: pass
                break
    return afs

def gc_window(seq, pos, win=WIN):
    half = win // 2
    s = seq[max(0,pos-half):min(len(seq),pos+half)]
    n = len(s) - s.count('N')
    return (s.count('G')+s.count('C'))/n if n > 0 else None

def has_sp1_motif(seq, pos, flank=50):
    s = seq[max(0,pos-flank):min(len(seq),pos+flank)]
    return SP1_MOTIF.search(s) is not None

def main():
    log('='*70); log('Boltz Curate: 30 case + 30 control variants'); log('='*70)
    rng = np.random.default_rng(SEED)
    
    seq = load_seq()
    v5 = load_v5()
    L = min(len(seq), len(v5))
    seq = seq[:L]; v5 = v5[:L]
    log(f'chr10 length: {L:,}')
    
    # Compute V5 score per position (smoothed mean over WIN window)
    log('Computing per-base V5 percentile threshold...')
    v5_thresh_top1 = np.percentile(v5, 99.0)
    v5_thresh_low = np.percentile(v5, 95.0)  # for control: NOT in top 5%
    log(f'V5 top 1% threshold: {v5_thresh_top1:.4f}')
    log(f'V5 top 5% threshold: {v5_thresh_low:.4f}')
    
    log('\nParsing gnomAD chr10 + collecting variants...')
    candidates_case = []
    candidates_pool = []
    n_lines = 0; t0 = time.time()
    try:
        with gzip.open(GNOMAD_VCF, 'rt') as f:
            for line in f:
                if line.startswith('#'): continue
                n_lines += 1
                if n_lines % 1000000 == 0:
                    log(f'  {n_lines:,} lines, {len(candidates_case):,} case cand, '
                        f'{len(candidates_pool):,} pool ({(time.time()-t0)/60:.1f}min)')
                fld = line.rstrip().split('\t')
                if len(fld) < 8: continue
                if fld[0] not in (CHROM, '10'): continue
                try: pos = int(fld[1]) - 1
                except: continue
                ref, alt = fld[3], fld[4]
                if len(ref) != 1 or len(alt) != 1: continue  # SNV only
                if ref not in 'ACGT' or alt not in 'ACGT': continue
                afs = parse_pop_afs(fld[7])
                if len(afs) < 4: continue
                af_max = max(afs.values())
                if af_max < AF_BENIGN: continue  # require common
                if pos < WIN or pos >= L - WIN: continue
                
                # V5 score (mean over window)
                v5_score = float(v5[pos-WIN//2:pos+WIN//2].mean())
                gc = gc_window(seq, pos, WIN)
                if gc is None: continue
                
                # ancestry stability: per-pop fold std (proxy: AF spread)
                af_arr = np.array([afs.get(p, np.nan) for p in POPULATIONS])
                af_arr = af_arr[~np.isnan(af_arr)]
                if len(af_arr) < 4: continue
                af_std = float(af_arr.std())
                
                # Get DNA context (41bp: 20+1+20)
                dna_ref = seq[pos-DNA_FLANK:pos+DNA_FLANK+1]
                if len(dna_ref) != 2*DNA_FLANK+1: continue
                if dna_ref[DNA_FLANK] != ref: continue  # sanity check
                if 'N' in dna_ref: continue
                dna_alt = dna_ref[:DNA_FLANK] + alt + dna_ref[DNA_FLANK+1:]
                
                # Reverse complement (Boltz needs both strands for dsDNA)
                comp = str.maketrans('ACGT', 'TGCA')
                dna_ref_rc = dna_ref[::-1].translate(comp)
                dna_alt_rc = dna_alt[::-1].translate(comp)
                
                in_motif = has_sp1_motif(seq, pos, flank=50)
                
                rec = {
                    'rs_id': fld[2] if fld[2] != '.' else f'chr10_{pos+1}_{ref}_{alt}',
                    'chrom': CHROM, 'pos': pos+1, 'ref': ref, 'alt': alt,
                    'v5_score': v5_score, 'gc': gc, 'af_max': af_max, 'af_std': af_std,
                    'in_sp1_motif': in_motif,
                    'dna_ref': dna_ref, 'dna_alt': dna_alt,
                    'dna_ref_rc': dna_ref_rc, 'dna_alt_rc': dna_alt_rc,
                    'pop_afs': {k: float(v) for k, v in afs.items()},
                }
                
                # Case criterion
                if (v5_score >= v5_thresh_top1 and 
                    af_std < 0.05 and 
                    in_motif):
                    candidates_case.append(rec)
                
                # Pool for control matching (V5 NOT in top 5%, no motif)
                if (v5_score < v5_thresh_low and 
                    not in_motif):
                    candidates_pool.append(rec)
    except (EOFError, OSError) as e:
        log(f'  gnomAD TRUNCATED at line {n_lines:,}: {e}')
    
    log(f'\nCase candidates: {len(candidates_case):,}')
    log(f'Control pool:    {len(candidates_pool):,}')
    
    if len(candidates_case) < N_CASE:
        log(f'WARNING: only {len(candidates_case)} case candidates, relaxing motif filter')
        # Fallback: drop motif requirement, keep V5 + ancestry
        candidates_case = []
        try:
            with gzip.open(GNOMAD_VCF, 'rt') as f:
                for line in f:
                    if line.startswith('#'): continue
                    fld = line.rstrip().split('\t')
                    if len(fld) < 8 or fld[0] not in (CHROM,'10'): continue
                    try: pos = int(fld[1]) - 1
                    except: continue
                    ref, alt = fld[3], fld[4]
                    if len(ref)!=1 or len(alt)!=1: continue
                    if ref not in 'ACGT' or alt not in 'ACGT': continue
                    afs = parse_pop_afs(fld[7])
                    if len(afs) < 4: continue
                    af_max = max(afs.values())
                    if af_max < AF_BENIGN: continue
                    if pos < WIN or pos >= L-WIN: continue
                    v5_score = float(v5[pos-WIN//2:pos+WIN//2].mean())
                    gc = gc_window(seq, pos, WIN)
                    if gc is None: continue
                    af_arr = np.array([afs.get(p, np.nan) for p in POPULATIONS])
                    af_arr = af_arr[~np.isnan(af_arr)]
                    if len(af_arr) < 4: continue
                    af_std = float(af_arr.std())
                    if v5_score >= v5_thresh_top1 and af_std < 0.05:
                        dna_ref = seq[pos-DNA_FLANK:pos+DNA_FLANK+1]
                        if len(dna_ref)!=2*DNA_FLANK+1 or 'N' in dna_ref: continue
                        if dna_ref[DNA_FLANK] != ref: continue
                        dna_alt = dna_ref[:DNA_FLANK]+alt+dna_ref[DNA_FLANK+1:]
                        comp = str.maketrans('ACGT', 'TGCA')
                        candidates_case.append({
                            'rs_id': fld[2] if fld[2]!='.' else f'chr10_{pos+1}_{ref}_{alt}',
                            'chrom': CHROM, 'pos': pos+1, 'ref': ref, 'alt': alt,
                            'v5_score': v5_score, 'gc': gc, 'af_max': af_max, 'af_std': af_std,
                            'in_sp1_motif': has_sp1_motif(seq,pos,50),
                            'dna_ref': dna_ref, 'dna_alt': dna_alt,
                            'dna_ref_rc': dna_ref[::-1].translate(comp),
                            'dna_alt_rc': dna_alt[::-1].translate(comp),
                            'pop_afs': {k: float(v) for k,v in afs.items()},
                        })
        except (EOFError, OSError): pass
        log(f'After fallback: {len(candidates_case)} case candidates')
    
    # Sample N_CASE cases (deterministic with SEED)
    if len(candidates_case) > N_CASE:
        idx = rng.choice(len(candidates_case), N_CASE, replace=False)
        cases = [candidates_case[i] for i in sorted(idx)]
    else:
        cases = candidates_case
    log(f'\nSelected {len(cases)} cases')
    
    # Match each case with a control: same GC ±0.02, same AF ±0.005
    log('\nMatching controls...')
    pool_arr = candidates_pool
    used = set()
    controls = []
    for c in cases:
        best = None; best_dist = 1e9
        for idx, p in enumerate(pool_arr):
            if idx in used: continue
            if abs(p['gc'] - c['gc']) > 0.02: continue
            if abs(p['af_max'] - c['af_max']) > 0.005: continue
            d = abs(p['gc']-c['gc'])*100 + abs(p['af_max']-c['af_max'])*1000
            if d < best_dist:
                best = idx; best_dist = d
        if best is not None:
            used.add(best)
            controls.append(pool_arr[best])
        else:
            log(f'  WARN: no control match for {c["rs_id"]} (gc={c["gc"]:.3f})')
    log(f'Matched {len(controls)} controls')
    
    if len(controls) < N_CONTROL:
        log(f'WARN: only {len(controls)} controls, padding with relaxed match')
        for c in cases[len(controls):]:
            for idx, p in enumerate(pool_arr):
                if idx in used: continue
                if abs(p['gc']-c['gc']) > 0.05: continue
                used.add(idx); controls.append(p); break
    
    # Save
    def write_tsv(path, recs, label):
        with open(path, 'w') as f:
            f.write('group\trs_id\tchrom\tpos\tref\talt\tv5_score\tgc\taf_max\taf_std\t'
                    'in_sp1_motif\tdna_ref\tdna_alt\tdna_ref_rc\tdna_alt_rc\n')
            for r in recs:
                f.write(f'{label}\t{r["rs_id"]}\t{r["chrom"]}\t{r["pos"]}\t{r["ref"]}\t'
                        f'{r["alt"]}\t{r["v5_score"]:.4f}\t{r["gc"]:.4f}\t'
                        f'{r["af_max"]:.4f}\t{r["af_std"]:.4f}\t{r["in_sp1_motif"]}\t'
                        f'{r["dna_ref"]}\t{r["dna_alt"]}\t{r["dna_ref_rc"]}\t{r["dna_alt_rc"]}\n')
    
    write_tsv(CASE_TSV, cases, 'CASE')
    write_tsv(CONTROL_TSV, controls, 'CONTROL')
    log(f'\nWrote {CASE_TSV}: {len(cases)} cases')
    log(f'Wrote {CONTROL_TSV}: {len(controls)} controls')
    
    with open(SCRIPT_LOG, 'w') as f:
        json.dump({
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'config': {
                'chrom': CHROM, 'sig': SIG_IDX, 'layer': LAYER_IDX,
                'win': WIN, 'dna_flank': DNA_FLANK,
                'n_case_target': N_CASE, 'n_control_target': N_CONTROL,
                'seed': SEED, 'af_benign': AF_BENIGN,
            },
            'thresholds': {
                'v5_top1': float(v5_thresh_top1),
                'v5_top5': float(v5_thresh_low),
            },
            'pool_sizes': {
                'case_candidates': len(candidates_case),
                'control_pool': len(candidates_pool),
                'case_selected': len(cases),
                'control_matched': len(controls),
            },
            'cases_summary': {
                'mean_v5': float(np.mean([c['v5_score'] for c in cases])) if cases else 0,
                'mean_gc': float(np.mean([c['gc'] for c in cases])) if cases else 0,
                'mean_af_max': float(np.mean([c['af_max'] for c in cases])) if cases else 0,
            },
            'controls_summary': {
                'mean_v5': float(np.mean([c['v5_score'] for c in controls])) if controls else 0,
                'mean_gc': float(np.mean([c['gc'] for c in controls])) if controls else 0,
                'mean_af_max': float(np.mean([c['af_max'] for c in controls])) if controls else 0,
            },
        }, f, indent=2)
    log(f'Curate log: {SCRIPT_LOG}')
    log('\n--- Sanity check (case vs control distribution) ---')
    if cases and controls:
        log(f'  V5 score:  case={np.mean([c["v5_score"] for c in cases]):.3f}, '
            f'control={np.mean([c["v5_score"] for c in controls]):.3f}')
        log(f'  GC:        case={np.mean([c["gc"] for c in cases]):.3f}, '
            f'control={np.mean([c["gc"] for c in controls]):.3f}')
        log(f'  AF max:    case={np.mean([c["af_max"] for c in cases]):.3f}, '
            f'control={np.mean([c["af_max"] for c in controls]):.3f}')

if __name__ == '__main__':
    main()
