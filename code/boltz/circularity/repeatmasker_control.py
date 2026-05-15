#!/usr/bin/env python3
"""EXP-1: RepeatMasker overlap analysis with universal ipTM loader."""
import subprocess, json, sys
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import mannwhitneyu, fisher_exact

sys.path.insert(0, str(Path(__file__).parent))
from _iptm_loader import load_iptm_universal

ROOT = Path('/root/autodl-tmp/boltz_rerun')
RMSK = Path('/root/autodl-fs/hg38_rmsk.bed')
OUT = ROOT / 'rmsk_results'
OUT.mkdir(parents=True, exist_ok=True)

def annotate(in_tsv, group_label):
    df = pd.read_csv(in_tsv, sep='\t')
    bed_p = OUT / f'variants_{group_label}.bed'
    with open(bed_p, 'w') as f:
        for _, r in df.iterrows():
            chrom = r['chrom'] if str(r['chrom']).startswith('chr') else f"chr{r['chrom']}"
            f.write(f"{chrom}\t{int(r['pos'])-1}\t{int(r['pos'])}\t{r['rs_id']}\n")
    cmd = f"bedtools intersect -a {bed_p} -b {RMSK} -wa -wb -loj"
    res = subprocess.run(cmd.split(), capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f'bedtools failed: {res.stderr}')
    rows, seen = [], set()
    for ln in res.stdout.strip().split('\n'):
        if not ln: continue
        p = ln.split('\t')
        rs = p[3]
        if rs in seen: continue
        seen.add(rs)
        cls = p[7] if len(p) > 7 and p[7] != '.' else 'none'
        fam = p[8] if len(p) > 8 and p[8] != '.' else 'none'
        rows.append({'rs_id': rs, 'in_repeat': int(cls != 'none'),
                    'rmsk_class': cls, 'rmsk_family': fam})
    df_rm = pd.DataFrame(rows)
    df_full = df.merge(df_rm, on='rs_id', how='left')
    df_full['in_repeat'] = df_full['in_repeat'].fillna(0).astype(int)
    return df_full

def main():
    print('='*60)
    print('EXP-1: RepeatMasker overlap')
    print('='*60)

    case = annotate(ROOT/'case_variants.tsv', 'case')
    ctrl = annotate(ROOT/'control_variants.tsv', 'control')
    df = pd.concat([case, ctrl], ignore_index=True)
    df.to_csv(OUT/'all_with_rmsk.tsv', sep='\t', index=False)

    # Fisher
    n_case_rep = (df.loc[df.group=='CASE', 'in_repeat']==1).sum()
    n_case_tot = (df.group=='CASE').sum()
    n_ctrl_rep = (df.loc[df.group=='CONTROL', 'in_repeat']==1).sum()
    n_ctrl_tot = (df.group=='CONTROL').sum()
    odds, p_f = fisher_exact([[n_case_rep, n_case_tot-n_case_rep],
                              [n_ctrl_rep, n_ctrl_tot-n_ctrl_rep]])
    print(f'\n--- Repeat-region enrichment ---')
    print(f'  Case in repeat:    {n_case_rep}/{n_case_tot} ({n_case_rep/n_case_tot:.1%})')
    print(f'  Control in repeat: {n_ctrl_rep}/{n_ctrl_tot} ({n_ctrl_rep/n_ctrl_tot:.1%})')
    print(f'  Fisher OR={odds:.2f}, p={p_f:.4f}')

    # Repeat class breakdown
    print('\n--- Repeat class breakdown (which categories?) ---')
    for grp in ['CASE', 'CONTROL']:
        sub = df.loc[df.group == grp]
        cnt = sub['rmsk_class'].value_counts()
        print(f'  {grp}:')
        for cls, n in cnt.items():
            print(f'    {cls}: {n}')

    # Per-TF case-control with vs without repeat exclusion
    print(f'\n--- Per-TF case-control |Δ-ipTM| (full vs excluding repeats) ---')
    tf_dirs = {'SP1': 'variants', 'CTCF': 'variants_ctcf',
               'GR': 'variants_gr', 'MAX': 'variants_max'}
    results = []
    for tf, d in tf_dirs.items():
        df_iptm = load_iptm_universal(tf, str(ROOT/d))
        if df_iptm.empty:
            print(f'  {tf}: no Boltz data yet')
            continue
        col = f'delta_iptm_{tf.lower()}'
        m = df.merge(df_iptm[['rs_id', col]], on='rs_id', how='left').dropna(subset=[col])

        case_v = m.loc[m.group=='CASE', col].values
        ctrl_v = m.loc[m.group=='CONTROL', col].values
        if len(case_v)<5 or len(ctrl_v)<5:
            print(f'  {tf}: insufficient data (case={len(case_v)} ctrl={len(ctrl_v)})')
            continue
        u, p_full = mannwhitneyu(case_v, ctrl_v, alternative='less')

        nv = m[m.in_repeat==0]
        case_n = nv.loc[nv.group=='CASE', col].values
        ctrl_n = nv.loc[nv.group=='CONTROL', col].values
        if len(case_n)>=3 and len(ctrl_n)>=3:
            _, p_excl = mannwhitneyu(case_n, ctrl_n, alternative='less')
            print(f'  {tf:5s} FULL  n={len(case_v):2d}/{len(ctrl_v):2d}: '
                  f'med {np.median(case_v):.4f} vs {np.median(ctrl_v):.4f}, p={p_full:.4f}')
            print(f'        EXCL  n={len(case_n):2d}/{len(ctrl_n):2d}: '
                  f'med {np.median(case_n):.4f} vs {np.median(ctrl_n):.4f}, p={p_excl:.4f}')
            results.append({'tf': tf, 'p_full': p_full, 'p_excl': p_excl,
                'n_case_excl': len(case_n), 'n_ctrl_excl': len(ctrl_n),
                'med_case_excl': np.median(case_n), 'med_ctrl_excl': np.median(ctrl_n)})
        else:
            print(f'  {tf:5s} FULL  n={len(case_v):2d}/{len(ctrl_v):2d}: p={p_full:.4f}')
            print(f'        too few non-repeat for excl analysis')

    pd.DataFrame(results).to_csv(OUT/'per_tf_excl_repeat.tsv', sep='\t', index=False)
    print(f'\nOutputs: {OUT}/')

if __name__ == '__main__':
    main()
