#!/usr/bin/env python3
"""EXP-9: 4 TF meta-analysis (final).
Input: SP1+CTCF+GR+MAX |Δ-ipTM| per variant.
Output: per-TF stats, Stouffer combined p, forest plot data, 
        cross-TF correlation matrix (decorrelation evidence)."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, norm, pearsonr

sys.path.insert(0, str(Path(__file__).parent))
from _iptm_loader import load_iptm_universal

ROOT = Path('/root/autodl-tmp/boltz_rerun')
OUT = ROOT / '4tf_meta'
OUT.mkdir(parents=True, exist_ok=True)

TF_DIRS = {'SP1': 'variants', 'CTCF': 'variants_ctcf', 'EGR1': 'variants_egr1',
           'GR': 'variants_gr', 'MAX': 'variants_max'}

def cohen_d(x, y):
    nx, ny = len(x), len(y)
    s = np.sqrt(((nx-1)*np.var(x, ddof=1) + (ny-1)*np.var(y, ddof=1)) / (nx+ny-2))
    return (np.mean(x) - np.mean(y)) / s if s > 0 else 0.0

def cohen_d_ci(x, y, n_boot=2000):
    rng = np.random.RandomState(42)
    boots = []
    for _ in range(n_boot):
        xb = rng.choice(x, len(x), replace=True)
        yb = rng.choice(y, len(y), replace=True)
        boots.append(cohen_d(xb, yb))
    return np.percentile(boots, 2.5), np.percentile(boots, 97.5)

def stouffer(p_values):
    """Stouffer's combined p (one-sided)."""
    z = norm.isf(np.array(p_values))  # z = -Phi^{-1}(p) for upper-tail
    z_combined = np.sum(z) / np.sqrt(len(z))
    return norm.sf(z_combined), z_combined

def fisher_combined(p_values):
    """Fisher's combined p as a sanity check."""
    chi2 = -2 * np.sum(np.log(np.array(p_values)))
    df = 2 * len(p_values)
    from scipy.stats import chi2 as chi2dist
    return chi2dist.sf(chi2, df), chi2

def main():
    print('='*70)
    print('EXP-9: 4-TF meta-analysis')
    print('='*70)

    # Load case+control assignment
    case = pd.read_csv(ROOT/'case_variants.tsv', sep='\t')
    ctrl = pd.read_csv(ROOT/'control_variants.tsv', sep='\t')
    df_meta = pd.concat([case, ctrl], ignore_index=True)[['rs_id', 'group']]

    # Load |Δ-ipTM| per TF
    for tf, dirname in TF_DIRS.items():
        df_tf = load_iptm_universal(tf, str(ROOT/dirname))
        if df_tf.empty:
            print(f'  {tf}: 0 variants — skip merge')
            continue
        # Take only the delta column
        df_meta = df_meta.merge(df_tf[['rs_id', f'delta_iptm_{tf.lower()}']],
                               on='rs_id', how='left')
        print(f'  {tf}: merged {df_tf.shape[0]} variants')

    df_meta.to_csv(OUT/'all_tf_per_variant.tsv', sep='\t', index=False)

    # ===== Per-TF Mann-Whitney + Cohen's d + 95% CI =====
    print('\n--- Per-TF case-control comparison ---\n')
    print(f'{"TF":<6} {"n_case":<8} {"n_ctrl":<8} {"med_case":<10} {"med_ctrl":<10} '
          f'{"p_one":<10} {"p_two":<10} {"p_bonf":<10} {"d":<8} {"CI95":<22}')
    print('-' * 110)
    per_tf = []
    for tf in TF_DIRS.keys():
        col = f'delta_iptm_{tf.lower()}'
        if col not in df_meta.columns:
            print(f'  {tf}: NO DATA')
            continue
        valid = df_meta.dropna(subset=[col])
        case_v = valid.loc[valid.group=='CASE', col].values
        ctrl_v = valid.loc[valid.group=='CONTROL', col].values
        if len(case_v) < 5 or len(ctrl_v) < 5:
            print(f'  {tf}: insufficient (case={len(case_v)} ctrl={len(ctrl_v)})')
            continue
        u, p_one = mannwhitneyu(case_v, ctrl_v, alternative='less')
        _, p_two = mannwhitneyu(case_v, ctrl_v, alternative='two-sided')
        d = cohen_d(case_v, ctrl_v)
        d_lo, d_hi = cohen_d_ci(case_v, ctrl_v)
        med_c = np.median(case_v); med_o = np.median(ctrl_v)
        p_bonf = min(p_one * 4, 1.0)
        sig = '***' if p_bonf < 0.001 else '**' if p_bonf < 0.01 else '*' if p_bonf < 0.05 else 'n.s.'
        print(f'{tf:<6} {len(case_v):<8} {len(ctrl_v):<8} '
              f'{med_c:<10.4f} {med_o:<10.4f} '
              f'{p_one:<10.4f} {p_two:<10.4f} {p_bonf:<10.4f} '
              f'{d:<+8.3f} [{d_lo:+.2f},{d_hi:+.2f}] {sig}')
        per_tf.append({
            'tf': tf, 'n_case': len(case_v), 'n_ctrl': len(ctrl_v),
            'med_case': med_c, 'med_ctrl': med_o,
            'mean_case': np.mean(case_v), 'mean_ctrl': np.mean(ctrl_v),
            'mw_u': u, 'p_one_sided': p_one, 'p_two_sided': p_two,
            'p_bonferroni': p_bonf,
            'cohen_d': d, 'd_ci_lo': d_lo, 'd_ci_hi': d_hi
        })

    df_results = pd.DataFrame(per_tf)
    df_results.to_csv(OUT/'per_tf_results.tsv', sep='\t', index=False)

    # ===== Combined p =====
    if len(per_tf) >= 2:
        ps = df_results['p_one_sided'].values
        p_stouffer, z = stouffer(ps)
        p_fisher, chi2 = fisher_combined(ps)
        print(f'\n--- Combined evidence across {len(ps)} TFs ---')
        print(f'  Stouffer Z = {z:.3f}, combined p = {p_stouffer:.6f}')
        print(f'  Fisher χ² = {chi2:.2f}, combined p = {p_fisher:.6f}')

    # ===== Pre-registered decision =====
    n_sig = (df_results['p_bonferroni'] < 0.05).sum()
    n_sig_dir = ((df_results['p_one_sided'] < 0.05)).sum()
    n_same_dir = (df_results['med_case'] < df_results['med_ctrl']).sum()
    print(f'\n--- Pre-registered H1 decision (n={len(df_results)} TFs) ---')
    print(f'  TFs with p_bonf < 0.05: {n_sig}/{len(df_results)}')
    print(f'  TFs with p_one < 0.05:  {n_sig_dir}/{len(df_results)}')
    print(f'  TFs in predicted direction: {n_same_dir}/{len(df_results)}')
    if n_sig >= 3:
        verdict = 'H1 STRONGLY SUPPORTED (≥3/4 Bonferroni-significant)'
    elif n_sig_dir >= 3:
        verdict = 'H1 SUPPORTED (≥3/4 nominally significant)'
    elif n_same_dir == len(df_results):
        verdict = 'H1 PARTIALLY SUPPORTED (all same direction; underpowered)'
    elif n_same_dir >= len(df_results) - 1:
        verdict = 'H1 MIXED (most same direction)'
    else:
        verdict = 'H1 NOT SUPPORTED'
    print(f'  Verdict: {verdict}')

    # ===== Cross-TF correlation =====
    print('\n--- Cross-TF |Δ-ipTM| correlation matrix ---')
    cols = [f'delta_iptm_{t.lower()}' for t in TF_DIRS.keys()
            if f'delta_iptm_{t.lower()}' in df_meta.columns]
    if len(cols) >= 2:
        corr = df_meta[cols].dropna().corr(method='pearson')
        corr.to_csv(OUT/'cross_tf_correlation.tsv', sep='\t')
        print(corr.to_string())
        n = len(cols)
        offdiag = []
        for i in range(n):
            for j in range(i+1, n):
                offdiag.append(corr.iloc[i, j])
        if offdiag:
            print(f'\n  Off-diagonal mean: {np.mean(offdiag):+.3f} (n={len(offdiag)} pairs)')
            if np.mean(offdiag) < 0.3:
                print('  → TFs show low cross-correlation, supporting independence of replications')

    # Final verdict file
    with open(OUT/'verdict.txt', 'w') as f:
        f.write(f'Verdict: {verdict}\n\n')
        f.write(f'Per-TF results:\n{df_results.to_string()}\n\n')
        if len(per_tf) >= 2:
            f.write(f'Stouffer combined p = {p_stouffer:.6f} (z={z:.3f})\n')
            f.write(f'Fisher combined p = {p_fisher:.6f}\n')

    print(f'\nAll outputs in: {OUT}/')

if __name__ == '__main__':
    main()
