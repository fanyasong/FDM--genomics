#!/usr/bin/env python3
"""EXP-4: MAX (P61244) bHLH-LZ DBD Boltz on same 60 variants.
Residues 22-102 (81 aa). MAX binds DNA as homodimer."""
import os
os.environ['MKL_THREADING_LAYER'] = 'GNU'
os.environ['MKL_SERVICE_FORCE_INTEL'] = '1'

import sys, time, json, subprocess
from pathlib import Path
import pandas as pd

ROOT = Path('/root/autodl-tmp/boltz_rerun')
OUT_DIR = ROOT / 'variants_max'
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG = ROOT / 'max_runner.log'

MAX_DBD = ('ADKRAHHNALERKRRDHIKDSFHSLRDSVPSLQGEKASRAQILDKATEYIQYMRRKNHTHQQDIDDLKRQNALLEQQVRAL')
assert len(MAX_DBD) == 81, f'MAX DBD len mismatch: {len(MAX_DBD)}'

DIFFUSION_SAMPLES = 5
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
    # MAX is obligate homodimer
    yp.write_text(f"""version: 1
sequences:
  - protein:
      id: A
      sequence: {MAX_DBD}
      msa: {msa}
  - protein:
      id: B
      sequence: {MAX_DBD}
      msa: {msa}
  - dna:
      id: C
      sequence: {seq}
  - dna:
      id: D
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
    print(f'Running MAX Boltz on {len(df)} variants')

    msa = ROOT / 'local_msa' / 'max_dbd.a3m'
    msa = str(msa) if msa.exists() else 'empty'
    print(f'MSA: {msa}')

    log_f = open(LOG, 'a')
    log_f.write(f'\n=== {time.strftime("%Y-%m-%d %H:%M:%S")} ===\n')

    t_start = time.time()
    n_done = 0
    for i, r in df.iterrows():
        rs = r['rs_id']
        var_dir = OUT_DIR / f'var_{rs}'
        var_dir.mkdir(parents=True, exist_ok=True)
        if (var_dir / 'done.flag').exists():
            print(f'  [resume] {rs} done')
            n_done += 1
            continue
        for allele in ['REF', 'ALT']:
            yp = write_yaml(rs, r['dna_ref'], r['dna_alt'], allele, var_dir, msa)
            rc, dt, err = run_one(yp, var_dir)
            if rc != 0:
                msg = f'  [FAIL] {rs} {allele} rc={rc}: {err[-300:]}'
                print(msg); log_f.write(msg+'\n'); log_f.flush()
                continue
            iptms = parse_iptm(yp, var_dir)
            print(f'  {rs} {allele}: ipTMs={iptms} ({dt:.0f}s)')
        (var_dir / 'done.flag').touch()
        n_done += 1
        elapsed = (time.time() - t_start) / 60
        eta = elapsed / max(n_done, 1) * (len(df) - n_done)
        print(f'  --- {n_done}/{len(df)} done, elapsed {elapsed:.0f}m, ETA {eta:.0f}m ---')

    log_f.close()
    print(f'\nDone in {(time.time()-t_start)/60:.1f} min')

if __name__ == '__main__':
    main()
