#!/usr/bin/env python3
"""Boltz runner v2: local MSA, no server dependency.
Uses pre-cached SP1 DBD MSA at /root/autodl-tmp/boltz_rerun/local_msa/sp1_dbd.a3m
"""
import json, time, subprocess, sys
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np
from scipy import stats

OUT_DIR = Path('/root/autodl-tmp/boltz_rerun')
CASE_TSV = OUT_DIR / 'case_variants.tsv'
CONTROL_TSV = OUT_DIR / 'control_variants.tsv'
PROGRESS = OUT_DIR / 'progress.json'
ERRORS_LOG = OUT_DIR / 'errors.log'
RUN_LOG = OUT_DIR / 'run.log'

# SP1 zinc finger DBD (UniProt P08047 residues 622-708)
SP1_DBD = "KKQHICHIQGCGKVYGKTSHLRAHLRWHTGERPFMCTWSYCGKRFTRSDELQRHKRTHTGEKKFACPECPKRFMRSDHLSKHIKTH"
SP1_MSA_PATH = "/root/autodl-tmp/boltz_rerun/local_msa/sp1_dbd.a3m"

DIFFUSION_SAMPLES = 2
RECYCLING_STEPS = 2
INTERIM_CHECK_EVERY = 20
STOP_P_LO = 0.001
STOP_P_HI = 0.5
MIN_N_FOR_NULL_STOP = 30
TIMEOUT_PER_BOLTZ = 300  # sec; was 600 but with no MSA server, shouldn't need that long

def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(RUN_LOG, 'a') as f: f.write(line + '\n')

def err(msg):
    line = f'[{time.strftime("%H:%M:%S")}] ERROR: {msg}'
    print(line, flush=True)
    with open(ERRORS_LOG, 'a') as f: f.write(line + '\n')

def load_variants():
    rows = []
    for path, group in [(CASE_TSV, 'CASE'), (CONTROL_TSV, 'CONTROL')]:
        if not path.exists():
            err(f'Missing {path}'); sys.exit(1)
        with open(path) as f:
            header = f.readline().rstrip('\n').split('\t')
            for line in f:
                fld = line.rstrip('\n').split('\t')
                rec = dict(zip(header, fld))
                rec['group'] = group
                rows.append(rec)
    return rows

def write_yaml(yaml_path, dna_fwd, dna_rc):
    """Write Boltz YAML with local MSA - NO MSA SERVER."""
    with open(yaml_path, 'w') as f:
        f.write('version: 1\n')
        f.write('sequences:\n')
        f.write('  - protein:\n')
        f.write('      id: A\n')
        f.write(f'      sequence: {SP1_DBD}\n')
        f.write(f'      msa: {SP1_MSA_PATH}\n')
        f.write('  - dna:\n')
        f.write('      id: B\n')
        f.write(f'      sequence: {dna_fwd}\n')
        f.write('  - dna:\n')
        f.write('      id: C\n')
        f.write(f'      sequence: {dna_rc}\n')

def run_boltz(yaml_path, out_dir, name):
    """Run Boltz with local MSA only; NO --use_msa_server flag."""
    cmd = [
        'boltz', 'predict', str(yaml_path),
        '--out_dir', str(out_dir),
        '--diffusion_samples', str(DIFFUSION_SAMPLES),
        '--recycling_steps', str(RECYCLING_STEPS),
        '--no_kernels',
    ]
    t0 = time.time()
    import os
    env = os.environ.copy()
    env['MKL_THREADING_LAYER'] = 'GNU'
    env['MKL_SERVICE_FORCE_INTEL'] = '1'
    try:
        result = subprocess.run(cmd, capture_output=True, text=True,
                                timeout=TIMEOUT_PER_BOLTZ, env=env)
    except subprocess.TimeoutExpired:
        err(f'{name}: timeout after {TIMEOUT_PER_BOLTZ}s'); return None
    elapsed = time.time() - t0
    if result.returncode != 0:
        err(f'{name}: rc={result.returncode}, stderr tail: {result.stderr[-300:]}')
        return None
    pred_dir = out_dir / f'boltz_results_{yaml_path.stem}' / 'predictions' / yaml_path.stem
    conf_files = sorted(pred_dir.glob('confidence_*_model_*.json'))
    if not conf_files:
        err(f'{name}: no confidence JSON in {pred_dir}'); return None
    iptms = []
    for cf in conf_files:
        try:
            d = json.load(open(cf))
            iptm = d.get('iptm')
            if iptm is None or not 0 <= iptm <= 1:
                err(f'{name}: invalid iptm={iptm}'); continue
            iptms.append(iptm)
        except Exception as e:
            err(f'{name}: parse {cf} failed: {e}')
    if not iptms:
        err(f'{name}: no valid iptm'); return None
    return {
        'iptm_models': iptms,
        'iptm_mean': float(np.mean(iptms)),
        'iptm_max': float(np.max(iptms)),
        'elapsed_sec': elapsed,
    }

def process_variant(rec, idx, total, t_start_global):
    rs_id = rec['rs_id'].replace(':','_').replace('>','_')
    var_dir = OUT_DIR / 'variants' / rs_id
    done_file = var_dir / 'done.txt'
    if done_file.exists():
        try: return json.load(open(var_dir / 'result.json'))
        except: pass
    var_dir.mkdir(parents=True, exist_ok=True)
    log(f'[{idx+1}/{total}] {rec["group"]} {rs_id} (V5={float(rec["v5_score"]):.3f})')
    
    result = {'rs_id': rs_id, 'group': rec['group'], 'pos': int(rec['pos']),
              'v5_score': float(rec['v5_score']), 'gc': float(rec['gc']),
              'af_max': float(rec['af_max'])}
    
    for allele in ['ref', 'alt']:
        dna_fwd = rec[f'dna_{allele}']
        dna_rc = rec[f'dna_{allele}_rc']
        allele_dir = var_dir / allele
        allele_dir.mkdir(exist_ok=True)
        yaml_path = allele_dir / f'{rs_id}_{allele}.yaml'
        write_yaml(yaml_path, dna_fwd, dna_rc)
        out = run_boltz(yaml_path, allele_dir, f'{rs_id}_{allele}')
        if out is None:
            err(f'{rs_id} {allele}: FAILED, retrying once...')
            time.sleep(3)
            out = run_boltz(yaml_path, allele_dir, f'{rs_id}_{allele}_retry')
        if out is None:
            result[f'iptm_{allele}'] = None
            result[f'error_{allele}'] = 'failed twice'
        else:
            result[f'iptm_{allele}'] = out['iptm_mean']
            result[f'iptm_{allele}_max'] = out['iptm_max']
            result[f'iptm_{allele}_elapsed'] = out['elapsed_sec']
            result[f'iptm_{allele}_models'] = out['iptm_models']
    
    if (result.get('iptm_ref') is not None and result.get('iptm_alt') is not None):
        result['delta_iptm'] = result['iptm_ref'] - result['iptm_alt']
        result['abs_delta_iptm'] = abs(result['delta_iptm'])
    
    json.dump(result, open(var_dir / 'result.json', 'w'), indent=2)
    done_file.write_text(f'{datetime.now().isoformat()}\n')
    update_progress(idx+1, total, t_start_global)
    return result

def update_progress(n_done, n_total, t_start):
    elapsed = time.time() - t_start
    eta = (elapsed / max(n_done, 1)) * (n_total - n_done)
    p = {
        'timestamp': datetime.now().isoformat(),
        'n_done': n_done, 'n_total': n_total,
        'frac': n_done/n_total,
        'elapsed_min': round(elapsed/60, 1),
        'eta_min': round(eta/60, 1),
        'eta_finish': (datetime.now() + timedelta(seconds=eta)).strftime('%H:%M:%S'),
    }
    json.dump(p, open(PROGRESS, 'w'), indent=2)

def collect_results():
    out = []
    for vd in (OUT_DIR / 'variants').glob('*/result.json'):
        try: out.append(json.load(open(vd)))
        except: pass
    return out

def interim_test(results):
    case_d = [r['abs_delta_iptm'] for r in results 
              if r['group']=='CASE' and r.get('abs_delta_iptm') is not None]
    ctrl_d = [r['abs_delta_iptm'] for r in results 
              if r['group']=='CONTROL' and r.get('abs_delta_iptm') is not None]
    if len(case_d) < 5 or len(ctrl_d) < 5:
        return {'n_case': len(case_d), 'n_ctrl': len(ctrl_d), 'p_one_sided': None}
    u, p = stats.mannwhitneyu(case_d, ctrl_d, alternative='greater')
    pooled = np.sqrt(0.5*(np.var(case_d) + np.var(ctrl_d)))
    cd = (np.mean(case_d) - np.mean(ctrl_d)) / max(pooled, 1e-9)
    return {
        'n_case': len(case_d), 'n_ctrl': len(ctrl_d),
        'median_case': float(np.median(case_d)), 'median_ctrl': float(np.median(ctrl_d)),
        'mean_case': float(np.mean(case_d)), 'mean_ctrl': float(np.mean(ctrl_d)),
        'mannwhitney_u': float(u), 'p_one_sided': float(p),
        'cohen_d': float(cd),
    }

def main():
    log('='*70); log('Boltz Runner v2 (local MSA, no server)'); log('='*70)
    variants = load_variants()
    n_case = sum(1 for v in variants if v['group']=='CASE')
    n_ctrl = sum(1 for v in variants if v['group']=='CONTROL')
    log(f'Loaded {len(variants)} variants ({n_case} case + {n_ctrl} control)')
    
    n_done_at_start = sum(1 for r in variants 
                          if (OUT_DIR / 'variants' / r['rs_id'].replace(':','_').replace('>','_') / 'done.txt').exists())
    log(f'Already done (resuming): {n_done_at_start}')
    
    t_global = time.time()
    last_interim = n_done_at_start
    
    for i, rec in enumerate(variants):
        process_variant(rec, i, len(variants), t_global)
        n_done_now = i + 1
        if (n_done_now - last_interim >= INTERIM_CHECK_EVERY):
            r = interim_test(collect_results())
            log(f'\n--- Interim n_done={n_done_now}: case={r.get("n_case")}, ctrl={r.get("n_ctrl")} ---')
            if r.get('p_one_sided') is not None:
                log(f'  median |Δ-ipTM|: case={r.get("median_case",0):.4f}, ctrl={r.get("median_ctrl",0):.4f}')
                log(f'  Mann-Whitney p={r["p_one_sided"]:.4g}, Cohen d={r["cohen_d"]:.3f}')
                if r['p_one_sided'] < STOP_P_LO:
                    log(f'  ✓ EARLY STOP: p < {STOP_P_LO}'); break
                if (r['p_one_sided'] > STOP_P_HI and 
                    min(r['n_case'], r['n_ctrl']) >= MIN_N_FOR_NULL_STOP):
                    log(f'  ✗ EARLY STOP: clear null'); break
                log('  → continuing')
            last_interim = n_done_now
    
    log('\n' + '='*70 + '\nFinal analysis\n' + '='*70)
    final = interim_test(collect_results())
    log(json.dumps(final, indent=2))
    json.dump({'final': final, 'all_results': collect_results()},
              open(OUT_DIR / 'final_results.json', 'w'), indent=2)
    log(f'\nWrote {OUT_DIR}/final_results.json')

if __name__ == '__main__':
    main()
