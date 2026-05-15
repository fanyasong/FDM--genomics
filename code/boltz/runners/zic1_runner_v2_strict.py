#!/usr/bin/env python3
"""Multi-ZF v3.10 STRICT: ZIC1 (Q15915) DBD Boltz on same 60 SP1 variants.
Residues 215-394 (180 aa). ZF cores: 225-260,269-296,302-326,332-356,362-384. STRICT UniProt-extracted with +/-10 aa flanks. Cys/His pattern verified.
Pre-registered: family-of-applicability test for ZIC1. DBD AUDITED 2026-05-14.
"""
import os
os.environ['MKL_THREADING_LAYER'] = 'GNU'
os.environ['MKL_SERVICE_FORCE_INTEL'] = '1'

import sys, time, json, subprocess
from pathlib import Path
import pandas as pd

ROOT = Path('/root/autodl-tmp/boltz_rerun')
OUT_DIR = ROOT / 'variants_zic1_v2'
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG = ROOT / 'zic1_v2_runner.log'

# EGR1 DBD: UniProt P18146 residues 333-419 (87 aa, 3 C2H2 ZnF)
ZIC1_DBD = ('RYMRQPIKQELICKWIEPEQLANPKKSCNKTFSTMHELVTHVTVEHVGGPEQSNHICFWEECPREGKPFKAKYKLVNHIRVHTGEKPFPCPFPGCGKVFARSENLKIHKRTHTGEKPFKCEFEGCDRRFANSSDRKKHMHVHTSDKPYLCKMCDKSYTHPSSLRKHMKVHESSSQGSQPS')
assert len(ZIC1_DBD) == 180, f'ZIC1 DBD len mismatch'

DIFFUSION_SAMPLES = 2
RECYCLING_STEPS = 2

def load_variants():
    case = pd.read_csv(ROOT/'case_variants.tsv', sep='\t')
    ctrl = pd.read_csv(ROOT/'control_variants.tsv', sep='\t')
    return pd.concat([case, ctrl], ignore_index=True)

def write_yaml(rs_id, dna_ref, dna_alt, allele, var_dir, msa):
    var_dir.mkdir(parents=True, exist_ok=True)
    yp = var_dir / f'{rs_id}_{allele}.yaml'
    seq = dna_ref if allele == 'REF' else dna_alt
    comp = {'A':'T','T':'A','C':'G','G':'C','N':'N'}
    seq_rc = ''.join(comp[b] for b in seq[::-1])
    yp.write_text(f"""version: 1
sequences:
  - protein:
      id: A
      sequence: {ZIC1_DBD}
      msa: {msa}
  - dna:
      id: B
      sequence: {seq}
  - dna:
      id: C
      sequence: {seq_rc}
""")
    return yp

def run_one(yp, out_dir):
    cmd = ['boltz', 'predict', str(yp),
           '--out_dir', str(out_dir),
           '--diffusion_samples', str(DIFFUSION_SAMPLES),
           '--recycling_steps', str(RECYCLING_STEPS),
           '--no_kernels', '--output_format', 'mmcif']
    t0 = time.time()
    res = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ})
    return res.returncode, time.time()-t0, res.stderr[-2000:]

def parse_iptm(yp, out_dir):
    pred = out_dir / f'boltz_results_{yp.stem}' / 'predictions'
    if not pred.exists(): return []
    out = []
    for sub in pred.iterdir():
        for jf in sub.glob('confidence_*.json'):
            try: out.append(json.load(open(jf))['iptm'])
            except: pass
    return out

def main():
    df = load_variants()
    print(f'Running ZIC1 Boltz [STRICT DBD v2] on {len(df)} variants', flush=True)

    msa = ROOT / 'local_msa' / 'zic1_dbd.a3m'
    msa = str(msa) if msa.exists() else 'empty'
    print(f'MSA: {msa}', flush=True)

    log_f = open(LOG, 'a')
    log_f.write(f'\n=== {time.strftime("%Y-%m-%d %H:%M:%S")} ===\n')

    t_start = time.time()
    n_done = 0
    for i, r in df.iterrows():
        rs = r['rs_id']
        var_dir = OUT_DIR / f'var_{rs}'
        var_dir.mkdir(parents=True, exist_ok=True)
        if (var_dir / 'done.flag').exists():
            print(f'  [resume] {rs} done', flush=True)
            n_done += 1
            continue
        for allele in ['REF', 'ALT']:
            yp = write_yaml(rs, r['dna_ref'], r['dna_alt'], allele, var_dir, msa)
            rc, dt, err = run_one(yp, var_dir)
            if rc != 0:
                msg = f'  [FAIL] {rs} {allele} rc={rc}: {err[-300:]}'
                print(msg, flush=True); log_f.write(msg+'\n'); log_f.flush()
                continue
            iptms = parse_iptm(yp, var_dir)
            print(f'  {rs} {allele}: ipTMs={iptms} ({dt:.0f}s)', flush=True)
        (var_dir / 'done.flag').touch()
        n_done += 1
        elapsed = (time.time() - t_start) / 60
        eta = elapsed / max(n_done, 1) * (len(df) - n_done)
        print(f'  --- {n_done}/{len(df)} done, elapsed {elapsed:.0f}m, ETA {eta:.0f}m ---', flush=True)

    log_f.close()
    print(f'\nDone in {(time.time()-t_start)/60:.1f} min', flush=True)

if __name__ == '__main__':
    main()
