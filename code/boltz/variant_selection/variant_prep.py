#!/usr/bin/env python3
"""
Add seq_ref_41bp / seq_alt_41bp columns to case_variants.tsv and
control_variants.tsv if missing. Idempotent: safe to re-run.
"""
import sys
from pathlib import Path
import pandas as pd

ROOT = Path('/root/autodl-tmp/boltz_rerun')
FASTA = Path('/root/autodl-fs/GRCh38.fa')   # adjust if your FASTA is elsewhere

# Try common alternative paths
for p in [Path('/root/autodl-fs/GRCh38.fa'),
          Path('/root/autodl-fs/hg38.fa'),
          Path('/root/autodl-tmp/GRCh38.fa'),
          Path('/root/autodl-tmp/hg38.fa')]:
    if p.exists():
        FASTA = p
        break
print(f'Using FASTA: {FASTA}')
if not FASTA.exists():
    print(f'[FATAL] no GRCh38 FASTA found. Locate yours and edit FASTA path.')
    sys.exit(1)

try:
    from pyfaidx import Fasta
except ImportError:
    print('Installing pyfaidx...')
    import subprocess
    subprocess.run(['pip', 'install', 'pyfaidx', '--break-system-packages'], check=True)
    from pyfaidx import Fasta

fa = Fasta(str(FASTA), as_raw=True)

def extract_41bp(chrom, pos, ref, alt):
    """Return (seq_ref, seq_alt) — 41bp window centred on variant."""
    chrom = str(chrom)
    if not chrom.startswith('chr'): chrom = 'chr' + chrom
    if chrom not in fa:
        if chrom.replace('chr', '') in fa:
            chrom = chrom.replace('chr', '')
        else:
            return None, None
    pos = int(pos)
    start = pos - 21        # 1-based VCF pos; pyfaidx is 0-based slicing
    end = pos + 20
    if start < 0: return None, None
    seq_ref = str(fa[chrom][start:end]).upper()
    if len(seq_ref) != 41: return None, None
    # Verify REF base matches FASTA at position 21 (0-indexed: 20)
    if seq_ref[20] != ref.upper():
        print(f'  [warn] {chrom}:{pos} REF mismatch: fasta={seq_ref[20]} vs tsv={ref}')
    seq_alt = seq_ref[:20] + alt.upper() + seq_ref[21:]
    return seq_ref, seq_alt

for fname in ['case_variants.tsv', 'control_variants.tsv']:
    fpath = ROOT / fname
    df = pd.read_csv(fpath, sep='\t')
    print(f'\n{fname}: {len(df)} variants, columns: {list(df.columns)}')
    if 'seq_ref_41bp' in df.columns and 'seq_alt_41bp' in df.columns:
        if df['seq_ref_41bp'].notna().all():
            print('  → already has 41bp seqs, skipping')
            continue
    
    # Find chrom/pos/ref/alt columns flexibly
    cols_lower = {c.lower(): c for c in df.columns}
    chrom_col = cols_lower.get('chrom', cols_lower.get('chromosome', cols_lower.get('chr')))
    pos_col   = cols_lower.get('pos',   cols_lower.get('position'))
    ref_col   = cols_lower.get('ref',   cols_lower.get('ref_allele'))
    alt_col   = cols_lower.get('alt',   cols_lower.get('alt_allele'))
    if None in (chrom_col, pos_col, ref_col, alt_col):
        print(f'  [FATAL] need columns: chrom/pos/ref/alt. Found: {list(df.columns)}')
        sys.exit(1)
    
    seqs_ref, seqs_alt = [], []
    for _, r in df.iterrows():
        s_ref, s_alt = extract_41bp(r[chrom_col], r[pos_col], r[ref_col], r[alt_col])
        seqs_ref.append(s_ref); seqs_alt.append(s_alt)
    df['seq_ref_41bp'] = seqs_ref
    df['seq_alt_41bp'] = seqs_alt
    n_ok = df['seq_ref_41bp'].notna().sum()
    print(f'  → extracted {n_ok}/{len(df)} sequences')
    df.to_csv(fpath, sep='\t', index=False)
    print(f'  → wrote back to {fpath}')

print('\nDone.')
