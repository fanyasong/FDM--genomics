#!/usr/bin/env python3
"""CTCF runner v2: minimal subprocess wrapper with full env passthrough."""
import json, time, subprocess, sys, os
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np
from scipy import stats

# CRITICAL: set MKL env vars BEFORE any other imports that might use MKL
os.environ['MKL_THREADING_LAYER'] = 'GNU'
os.environ['MKL_SERVICE_FORCE_INTEL'] = '1'

OUT_DIR = Path('/root/autodl-tmp/boltz_rerun')
CASE_TSV = OUT_DIR / 'case_variants.tsv'
CONTROL_TSV = OUT_DIR / 'control_variants.tsv'
CTCF_OUT = OUT_DIR / 'variants_ctcf'
CTCF_OUT.mkdir(exist_ok=True)
RUN_LOG = OUT_DIR / 'ctcf_run.log'
ERRORS = OUT_DIR / 'ctcf_errors.log'
PROGRESS = OUT_DIR / 'ctcf_progress.json'

CTCF_DBD = "YVCDLCSFTAKQLEQLQLHIRRHKAKLKPYHCSLCGKAFAQVNGHQSHLRSHRTGQKPYKCDLCSYACSLPGNLKKHIRTVHFGEHKE"
CTCF_MSA = "/root/autodl-tmp/boltz_rerun/local_msa/ctcf_dbd.a3m"
DIFFUSION_SAMPLES = 2; RECYCLING_STEPS = 2; TIMEOUT = 300

def log(m):
    line = f'[{time.strftime("%H:%M:%S")}] {m}'
    print(line, flush=True)
    with open(RUN_LOG, 'a') as f: f.write(line + '\n')

def err(m):
    line = f'[{time.strftime("%H:%M:%S")}] ERROR: {m}'
    print(line, flush=True)
    with open(ERRORS, 'a') as f: f.write(line + '\n')

def load_variants():
    rows = []
    for path, group in [(CASE_TSV, 'CASE'), (CONTROL_TSV, 'CONTROL')]:
        with open(path) as f:
            header = f.readline().rstrip('\n').split('\t')
            for line in f:
                fld = line.rstrip('\n').split('\t')
                rec = dict(zip(header, fld))
                rec['group'] = group
                rows.append(rec)
    return rows

def write_yaml(yaml_path, dna_fwd, dna_rc):
    with open(yaml_path, 'w') as f:
        f.write('version: 1\nsequences:\n')
        f.write('  - protein:\n      id: A\n')
        f.write(f'      sequence: {CTCF_DBD}\n')
        f.write(f'      msa: {CTCF_MSA}\n')
        f.write(f'  - dna:\n      id: B\n      sequence: {dna_fwd}\n')
        f.write(f'  - dna:\n      id: C\n      sequence: {dna_rc}\n')

def run_boltz(yaml_path, out_dir, name):
    """Run with full env inherited. MKL vars are set in os.environ at module load."""
    cmd = ['boltz','predict',str(yaml_path),'--out_dir',str(out_dir),
           '--diffusion_samples',str(DIFFUSION_SAMPLES),
           '--recycling_steps',str(RECYCLING_STEPS),'--no_kernels']
    t0 = time.time()
    # NO env= argument: subprocess inherits parent env which has MKL vars set
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        err(f'{name}: timeout'); return None
    elapsed = time.time() - t0
    if r.returncode != 0:
        err(f'{name}: rc={r.returncode}, stderr tail: {r.stderr[-300:]}')
        return None
    pred = out_dir / f'boltz_results_{yaml_path.stem}' / 'predictions' / yaml_path.stem
    confs = sorted(pred.glob('confidence_*_model_*.json'))
    if not confs:
        err(f'{name}: no JSON, stdout tail: {r.stdout[-200:]}')
        return None
    iptms = []
    for cf in confs:
        try:
            d = json.load(open(cf))
            ip = d.get('iptm')
            if ip is not None and 0 <= ip <= 1: iptms.append(ip)
        except: pass
    if not iptms: 
        err(f'{name}: no valid iptm parsed')
        return None
    return {'iptm_mean': float(np.mean(iptms)), 'iptm_models': iptms,
            'elapsed_sec': elapsed}

def main():
    log('='*70); log(f'CTCF Runner v2 (MKL vars set at module load)'); log('='*70)
    log(f'  MKL_THREADING_LAYER = {os.environ.get("MKL_THREADING_LAYER")}')
    log(f'  MKL_SERVICE_FORCE_INTEL = {os.environ.get("MKL_SERVICE_FORCE_INTEL")}')
    
    variants = load_variants()
    log(f'Loaded {len(variants)} variants')
    t0 = time.time()
    
    for i, rec in enumerate(variants):
        rs_id = rec['rs_id'].replace(':','_').replace('>','_')
        var_dir = CTCF_OUT / rs_id
        done = var_dir / 'done.txt'
        if done.exists(): continue
        var_dir.mkdir(parents=True, exist_ok=True)
        log(f'[{i+1}/{len(variants)}] {rec["group"]} {rs_id}')
        result = {'rs_id': rs_id, 'group': rec['group'], 'pos': int(rec['pos']),
                  'v5_score': float(rec['v5_score']), 'gc': float(rec['gc']),
                  'af_max': float(rec['af_max'])}
        for allele in ['ref','alt']:
            ad = var_dir/allele; ad.mkdir(exist_ok=True)
            yp = ad / f'{rs_id}_{allele}.yaml'
            write_yaml(yp, rec[f'dna_{allele}'], rec[f'dna_{allele}_rc'])
            o = run_boltz(yp, ad, f'{rs_id}_{allele}')
            if o is None:
                err(f'{rs_id} {allele} retry')
                time.sleep(3)
                o = run_boltz(yp, ad, f'{rs_id}_{allele}_retry')
            if o is None:
                result[f'iptm_{allele}'] = None
            else:
                result[f'iptm_{allele}'] = o['iptm_mean']
                result[f'iptm_{allele}_models'] = o['iptm_models']
        if (result.get('iptm_ref') is not None and result.get('iptm_alt') is not None):
            result['delta_iptm'] = result['iptm_ref'] - result['iptm_alt']
            result['abs_delta_iptm'] = abs(result['delta_iptm'])
        json.dump(result, open(var_dir/'result.json','w'), indent=2)
        done.write_text(datetime.now().isoformat())
        e = time.time()-t0
        eta = e/(i+1)*(len(variants)-i-1)
        json.dump({'n_done':i+1,'n_total':len(variants),
                   'elapsed_min':round(e/60,1),'eta_min':round(eta/60,1),
                   'eta_finish':(datetime.now()+timedelta(seconds=eta)).strftime('%H:%M:%S')},
                  open(PROGRESS,'w'),indent=2)
    
    log('='*70); log('CTCF FINAL'); log('='*70)
    results = [json.load(open(p)) for p in CTCF_OUT.glob('*/result.json')]
    case = [r['abs_delta_iptm'] for r in results if r['group']=='CASE' and r.get('abs_delta_iptm') is not None]
    ctrl = [r['abs_delta_iptm'] for r in results if r['group']=='CONTROL' and r.get('abs_delta_iptm') is not None]
    log(f'CTCF case n={len(case)}, ctrl n={len(ctrl)}')
    if len(case)>=5 and len(ctrl)>=5:
        u, p = stats.mannwhitneyu(case, ctrl, alternative='less')
        cd = (np.mean(case)-np.mean(ctrl))/max(np.sqrt(0.5*(np.var(case)+np.var(ctrl))), 1e-9)
        log(f'  median case={np.median(case):.4f}, ctrl={np.median(ctrl):.4f}')
        log(f'  M-W (case<ctrl): p={p:.4g}, Cohen d={cd:.3f}')
    json.dump({'all_results':results}, open(OUT_DIR/'ctcf_final_results.json','w'), indent=2)

if __name__ == '__main__':
    main()
