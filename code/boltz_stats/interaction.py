#!/usr/bin/env python3
"""EXP-7: V5 × phyloP interaction term.
DeepSeek attack #2 response: test whether V5 effect depends on phyloP context.
Pre-registered decision (H3):
  - If interaction p > 0.10 AND main β_V5 p < 0.05: support partial independence
  - If interaction p < 0.05: V5 effect context-dependent
Manuscript wording: orthogonal → partially independent (regardless)."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import mannwhitneyu

sys.path.insert(0, str(Path(__file__).parent))
from _iptm_loader import load_iptm_universal

ROOT = Path('/root/autodl-tmp/boltz_rerun')
OUT = ROOT / 'interaction_results'
OUT.mkdir(parents=True, exist_ok=True)

TF_DIRS = {'SP1': 'variants', 'CTCF': 'variants_ctcf',
           'GR': 'variants_gr', 'MAX': 'variants_max'}

def main():
    # Load variants meta (need phyloP — try existing phylop_stratified output first)
    case = pd.read_csv(ROOT/'case_variants.tsv', sep='\t')
    ctrl = pd.read_csv(ROOT/'control_variants.tsv', sep='\t')
    df_meta = pd.concat([case, ctrl], ignore_index=True)
    
    # Load phyloP from prior stratified analysis
    pp_json = Path('/root/autodl-tmp/boltz_rerun/phylop_stratified_data.json')
    if not pp_json.exists():
        # Try alternative location
        for cand in [Path('/root/autodl-tmp/gnomad/phylop_stratified_data.json'),
                     ROOT/'phylop_stratified_data.json']:
            if cand.exists():
                pp_json = cand; break
    if pp_json.exists():
        with open(pp_json) as f:
            pp_data = json.load(f)
        # Expected: list of dicts with rs_id, phyloP
        if isinstance(pp_data, list):
            df_pp = pd.DataFrame(pp_data)
        elif 'variants' in pp_data:
            df_pp = pd.DataFrame(pp_data['variants'])
        else:
            df_pp = pd.DataFrame(list(pp_data.values()))
        if 'phyloP' in df_pp.columns and ('rs_id' in df_pp.columns or 'variant_id' in df_pp.columns):
            id_col = 'rs_id' if 'rs_id' in df_pp.columns else 'variant_id'
            df_meta = df_meta.merge(df_pp[[id_col, 'phyloP']].rename(columns={id_col:'rs_id'}),
                                   on='rs_id', how='left')
            print(f'phyloP loaded: {df_meta["phyloP"].notna().sum()}/{len(df_meta)}')
        else:
            print(f'phyloP file format unclear, columns: {list(df_pp.columns)}')
            print('Continuing with no phyloP — interaction not possible')
    else:
        print('phyloP data not found at expected paths. Skipping interaction.')
        print('Searched: phylop_stratified_data.json')
        return

    # Long-format: stack TFs
    long_rows = []
    for tf, dirname in TF_DIRS.items():
        df_tf = load_iptm_universal(tf, str(ROOT/dirname))
        if df_tf.empty: continue
        col = f'delta_iptm_{tf.lower()}'
        sub = df_tf[['rs_id', col]].rename(columns={col: 'delta_iptm'})
        sub['tf'] = tf
        sub = sub.merge(df_meta[['rs_id', 'group', 'phyloP', 'gc', 'af_max']],
                       on='rs_id', how='left')
        long_rows.append(sub)
    df_long = pd.concat(long_rows, ignore_index=True).dropna(
        subset=['delta_iptm', 'phyloP'])
    df_long['v5_group'] = (df_long['group'] == 'CASE').astype(int)
    print(f'\nPooled long-format n = {len(df_long)} (variants × TFs)')

    # ===== Per-TF main + interaction =====
    print('\n--- Per-TF: main effects + V5×phyloP interaction ---')
    per_tf = []
    for tf in df_long['tf'].unique():
        sub = df_long[df_long.tf == tf]
        if len(sub) < 20:
            print(f'  {tf}: n={len(sub)} too small'); continue
        m_main = smf.ols('delta_iptm ~ v5_group + phyloP + gc + af_max', data=sub).fit()
        m_int = smf.ols('delta_iptm ~ v5_group * phyloP + gc + af_max', data=sub).fit()
        F, p_int_F, _ = m_int.compare_f_test(m_main)
        b_v5 = m_main.params.get('v5_group', np.nan)
        p_v5 = m_main.pvalues.get('v5_group', np.nan)
        b_pp = m_main.params.get('phyloP', np.nan)
        p_pp = m_main.pvalues.get('phyloP', np.nan)
        b_int = m_int.params.get('v5_group:phyloP', np.nan)
        p_int_t = m_int.pvalues.get('v5_group:phyloP', np.nan)
        print(f'  {tf:5s}: β_V5={b_v5:+.4f} (p={p_v5:.3f}), '
              f'β_phyloP={b_pp:+.4f} (p={p_pp:.3f}), '
              f'β_inter={b_int:+.4f} (p_t={p_int_t:.3f}, p_F={p_int_F:.3f})')
        per_tf.append({'tf': tf, 'n': len(sub),
            'beta_v5': b_v5, 'p_v5': p_v5,
            'beta_phylop': b_pp, 'p_phylop': p_pp,
            'beta_interaction': b_int, 'p_interaction_t': p_int_t,
            'p_interaction_F': p_int_F})

    df_pertf = pd.DataFrame(per_tf)
    df_pertf.to_csv(OUT/'per_tf_interaction.tsv', sep='\t', index=False)

    # ===== Pooled =====
    print('\n--- Pooled (with TF as fixed effect) ---')
    df_long['tf'] = df_long['tf'].astype('category')
    m_main = smf.ols('delta_iptm ~ v5_group + phyloP + C(tf) + gc + af_max', data=df_long).fit()
    m_int  = smf.ols('delta_iptm ~ v5_group * phyloP + C(tf) + gc + af_max', data=df_long).fit()
    F, p_pool_int, _ = m_int.compare_f_test(m_main)
    print(f'  Pooled β_V5 = {m_main.params["v5_group"]:+.4f} (p={m_main.pvalues["v5_group"]:.4f})')
    print(f'  Pooled β_phyloP = {m_main.params["phyloP"]:+.4f} (p={m_main.pvalues["phyloP"]:.4f})')
    print(f'  Pooled interaction p (F-test) = {p_pool_int:.4f}')

    # ===== Stratified =====
    print('\n--- phyloP-stratified per TF (3 terciles) ---')
    df_long['phylop_tercile'] = pd.qcut(df_long['phyloP'], 3, labels=['low','mid','high'])
    strat = []
    for tf in df_long.tf.cat.categories:
        for terc in ['low','mid','high']:
            sub = df_long[(df_long.tf==tf) & (df_long.phylop_tercile==terc)]
            case_v = sub[sub.v5_group==1]['delta_iptm'].values
            ctrl_v = sub[sub.v5_group==0]['delta_iptm'].values
            if len(case_v)<3 or len(ctrl_v)<3: continue
            _, p = mannwhitneyu(case_v, ctrl_v, alternative='less')
            strat.append({'tf':tf, 'tercile':terc,
                'n_case':len(case_v), 'n_ctrl':len(ctrl_v),
                'med_case':np.median(case_v), 'med_ctrl':np.median(ctrl_v),
                'p':p})
            print(f'  {tf:5s} {terc:4s}: case n={len(case_v):2d} med={np.median(case_v):.4f}, '
                  f'ctrl n={len(ctrl_v):2d} med={np.median(ctrl_v):.4f}, p={p:.3f}')
    pd.DataFrame(strat).to_csv(OUT/'phylop_stratified.tsv', sep='\t', index=False)

    # Verdict
    avg_p_v5 = np.median([r['p_v5'] for r in per_tf])
    print('\n--- Pre-registered H3 verdict ---')
    if p_pool_int > 0.10 and avg_p_v5 < 0.05:
        v = 'V5 effect partially independent of phyloP (interaction p>0.10, main p<0.05)'
    elif p_pool_int < 0.05:
        v = 'V5 effect context-dependent on phyloP'
    else:
        v = 'Mixed evidence; report transparently'
    print(f'  Verdict: {v}')
    print(f'  Manuscript text: "partially independent of evolutionary conservation" '
          f'(non-negotiable wording change regardless)')
    with open(OUT/'verdict.txt', 'w') as f:
        f.write(f'{v}\n\nPooled interaction p = {p_pool_int:.4f}\n'
                f'Median per-TF V5 p = {avg_p_v5:.4f}\n')

if __name__ == '__main__':
    main()
