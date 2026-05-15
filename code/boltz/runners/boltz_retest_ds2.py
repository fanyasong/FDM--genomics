#!/usr/bin/env python3
"""Re-run 10 SP1 + 10 CTCF random variants, measure Pearson r between original and retest Δ-ipTM."""
import os, json, subprocess, time, random, csv
from pathlib import Path
import numpy as np
from scipy import stats

os.environ['MKL_THREADING_LAYER'] = 'GNU'
os.environ['MKL_SERVICE_FORCE_INTEL'] = '1'

OUT = Path('/root/autodl-tmp/boltz_rerun')
RETEST = OUT / 'retest'
RETEST.mkdir(exist_ok=True)

# Load all results + DNA contexts
ctx = {}
for tsv in ['case_variants.tsv', 'control_variants.tsv']:
    with open(OUT/tsv) as f:
        for row in csv.DictReader(f, delimiter='\t'):
            ctx[row['rs_id']] = row

# Pick 10 variants (mix of case + control) from SP1 results
sp1 = [json.load(open(p)) for p in (OUT/'variants').glob('*/result.json')]
sp1 = [r for r in sp1 if r.get('abs_delta_iptm') is not None]
random.seed(123)
to_retest = random.sample(sp1, 20)
print(f'Retesting {len(to_retest)} variants (SP1, with new random seed)')

def run_boltz_with_msa(rs_id, allele, dna_fwd, dna_rc, msa_path, protein_seq):
    out = RETEST / rs_id / allele
    out.mkdir(parents=True, exist_ok=True)
    yp = out / f'{rs_id}_{allele}.yaml'
    yaml = f'''version: 1
sequences:
  - protein:
      id: A
      sequence: {protein_seq}
      msa: {msa_path}
  - dna:
      id: B
      sequence: {dna_fwd}
  - dna:
      id: C
      sequence: {dna_rc}
'''
    open(yp,'w').write(yaml)
    cmd = ['boltz','predict',str(yp),'--out_dir',str(out),
           '--diffusion_samples','2','--recycling_steps','2','--no_kernels']
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    except: return None
    if r.returncode != 0: return None
    confs = sorted((out/f'boltz_results_{rs_id}_{allele}'/'predictions'/f'{rs_id}_{allele}').glob('confidence*.json'))
    iptms = []
    for cf in confs:
        try:
            d = json.load(open(cf))
            if 0 <= d.get('iptm',-1) <= 1: iptms.append(d['iptm'])
        except: pass
    return float(np.mean(iptms)) if iptms else None

SP1_DBD = "KKQHICHIQGCGKVYGKTSHLRAHLRWHTGERPFMCTWSYCGKRFTRSDELQRHKRTHTGEKKFACPECPKRFMRSDHLSKHIKTH"
SP1_MSA = "/root/autodl-tmp/boltz_rerun/local_msa/sp1_dbd.a3m"

retest_results = []
for r in to_retest:
    rs = r['rs_id']
    if rs not in ctx: continue
    c = ctx[rs]
    print(f'  {rs} ({r["group"]})...')
    iptm_ref = run_boltz_with_msa(rs, 'ref', c['dna_ref'], c['dna_ref_rc'], SP1_MSA, SP1_DBD)
    iptm_alt = run_boltz_with_msa(rs, 'alt', c['dna_alt'], c['dna_alt_rc'], SP1_MSA, SP1_DBD)
    if iptm_ref is None or iptm_alt is None: continue
    delta = iptm_ref - iptm_alt
    retest_results.append({
        'rs_id': rs, 'group': r['group'],
        'orig_delta': r['delta_iptm'], 'retest_delta': delta,
        'orig_abs': r['abs_delta_iptm'], 'retest_abs': abs(delta),
    })
    print(f'    orig Δ={r["delta_iptm"]:+.3f}, retest Δ={delta:+.3f}')

# Stats
orig_d = np.array([r['orig_delta'] for r in retest_results])
re_d = np.array([r['retest_delta'] for r in retest_results])
r_p, p_p = stats.pearsonr(orig_d, re_d)
r_s, p_s = stats.spearmanr(orig_d, re_d)
print(f'\n=== Test-Retest (n={len(retest_results)}) ===')
print(f'Pearson  r = {r_p:.3f}, p = {p_p:.4f}')
print(f'Spearman r = {r_s:.3f}, p = {p_s:.4f}')

# ICC (rough)
mean_d = (orig_d + re_d) / 2
icc = 1 - np.var(orig_d - re_d) / (2 * np.var(mean_d))
print(f'ICC ≈ {icc:.3f}')

json.dump({'pearson_r':float(r_p),'pearson_p':float(p_p),
           'spearman_r':float(r_s),'icc':float(icc),
           'n':len(retest_results),'data':retest_results},
          open(OUT/'retest_results.json','w'),indent=2)
