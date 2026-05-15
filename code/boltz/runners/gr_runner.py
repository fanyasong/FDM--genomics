#!/usr/bin/env python3
"""EXP-3: GR (NR3C1) Boltz on the 60 SP1 case+control variants.
GR DBD: UniProt P04150 residues 421-486 (66 aa) - human GR DBD."""
import os
os.environ['MKL_THREADING_LAYER'] = 'GNU'
os.environ['MKL_SERVICE_FORCE_INTEL'] = '1'

import sys, time, json, subprocess
from pathlib import Path
import pandas as pd

ROOT = Path('/root/autodl-tmp/boltz_rerun')
OUT_DIR = ROOT / 'variants_gr'
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG = ROOT / 'gr_runner.log'

GR_DBD = ('CLVCSDEASGCHYGVLTCGSCKVFFKRAVEGQHNYLCAGRNDCIIDKIRRKNCPACRYRKCLQAGM')
assert len(GR_DBD) == 66, f'GR DBD len mismatch: {len(GR_DBD)}'

DIFFUSION_SAMPLES = 5
RECYCLING_STEPS = 2

def load_variants():
    """Read case+control TSVs and stack them."""
    case = pd.read_csv(ROOT/'case_variants.tsv', sep='\t')
    ctrl = pd.read_csv(ROOT/'control_variants.tsv', sep='\t')
    df = pd.concat([case, ctrl], ignore_index=True)
    return df

def write_yaml(rs_id, dna_ref, dna_alt, allele, var_dir, msa):
    var_dir.mkdir(parents=True, exist_ok=True)
    yp = var_dir / f'{rs_id}_{allele}.yaml'
    seq = dna_ref if allele == 'REF' else dna_alt
    # Compute reverse complement on the fly
    comp = {'A':'T','T':'A','C':'G','G':'C','N':'N'}
    seq_rc = ''.join(comp[b] for b in seq[::-1])
    yp.write_text(f"""version: 1
sequences:
  - protein:
      id: A
      sequence: {GR_DBD}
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
    print(f'Running GR Boltz on {len(df)} variants ('
          f'{(df.group=="CASE").sum()} case, {(df.group=="CONTROL").sum()} ctrl)')

    msa = ROOT / 'local_msa' / 'gr_dbd.a3m'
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
    print(f'Outputs: {OUT_DIR}')

if __name__ == '__main__':
    main()
