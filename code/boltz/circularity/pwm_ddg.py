#!/usr/bin/env python3
"""EXP-0: PWM ΔΔG calibration with universal ipTM loader."""
import json, math, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

sys.path.insert(0, str(Path(__file__).parent))
from _iptm_loader import load_iptm_universal

ROOT = Path('/root/autodl-tmp/boltz_rerun')
OUT = ROOT / 'pwm_ddg_results'
OUT.mkdir(parents=True, exist_ok=True)

PWM_COUNTS = {
'SP1': np.array([
    [104, 70, 0, 25, 4, 0, 14, 0, 0, 30],
    [70, 9, 14, 6, 81, 1, 168, 5, 9, 23],
    [54, 175, 233, 41, 153, 257, 73, 252, 250, 56],
    [29, 3, 10, 185, 19, 1, 2, 0, 0, 148]
], dtype=float),
'CTCF': np.array([
    [87,167,281,56,8,744,40,107,851,5,333,54,12,56,104,372,82,117,402],
    [291,145,49,800,903,13,528,433,11,0,3,12,0,8,733,13,482,322,181],
    [76,414,449,21,0,65,334,48,32,903,566,504,890,775,5,507,307,73,266],
    [459,187,134,36,2,91,11,324,18,3,9,341,8,71,67,17,37,396,59]
], dtype=float),
'GR': np.array([
    [193,103,529,55,486,38,158,124,108,138,12,15,67,0,16],
    [22,38,55,17,40,488,8,98,182,11,16,7,17,2,30],
    [276,377,29,524,9,15,156,242,168,135,455,9,9,8,33],
    [137,110,15,32,93,87,306,164,170,344,145,597,535,618,549]
], dtype=float),
'MAX': np.array([
    [0,116,9,4,0,0,9,0,2,0],
    [3,4,108,7,116,0,0,0,3,15],
    [114,0,0,3,0,0,107,116,2,93],
    [3,0,3,106,4,116,0,0,113,12]
], dtype=float),
}

RT = 0.5961
PSEUDOCOUNT = 0.5

def make_pwm(counts):
    c = counts + PSEUDOCOUNT
    f = c / c.sum(axis=0, keepdims=True)
    return np.log2(f / 0.25)

def score_seq(seq, pwm):
    nuc = {'A':0,'C':1,'G':2,'T':3}
    L_seq, L_pwm = len(seq), pwm.shape[1]
    if L_seq < L_pwm: return float('-inf')
    def best(s):
        b = -1e9
        for st in range(L_seq - L_pwm + 1):
            x = 0.0; ok = True
            for j in range(L_pwm):
                ch = s[st+j]
                if ch == 'N': ok=False; break
                x += pwm[nuc[ch], j]
            if ok and x > b: b = x
        return b
    comp = {'A':'T','T':'A','C':'G','G':'C','N':'N'}
    rc = ''.join(comp[ch] for ch in seq[::-1])
    return max(best(seq), best(rc))

def ddg(ref, alt, pwm):
    lr = score_seq(ref, pwm)
    la = score_seq(alt, pwm)
    if lr == float('-inf') or la == float('-inf'): return None
    return abs(RT * math.log(2) * (lr - la))

def main():
    print('='*60)
    print('EXP-0: PWM ΔΔG calibration')
    print('='*60)
    case = pd.read_csv(ROOT/'case_variants.tsv', sep='\t')
    ctrl = pd.read_csv(ROOT/'control_variants.tsv', sep='\t')
    df = pd.concat([case, ctrl], ignore_index=True)

    pwms = {tf: make_pwm(c) for tf, c in PWM_COUNTS.items()}

    # PWM ddG
    out_rows = []
    for _, r in df.iterrows():
        rec = {'rs_id': r['rs_id'], 'group': r['group']}
        for tf, p in pwms.items():
            d = ddg(r['dna_ref'], r['dna_alt'], p)
            rec[f'ddg_{tf.lower()}'] = d if d is not None else np.nan
        out_rows.append(rec)
    df_ddg = pd.DataFrame(out_rows)

    # Universal loader for each TF
    for tf, dirname in [('SP1','variants'), ('CTCF','variants_ctcf'),
                        ('GR','variants_gr'), ('MAX','variants_max')]:
        df_iptm = load_iptm_universal(tf, str(ROOT/dirname))
        if df_iptm.empty:
            print(f'  {tf}: 0 variants (still running or no data)')
            continue
        print(f'  {tf}: {len(df_iptm)} variants merged')
        # Take only the delta column to merge
        df_ddg = df_ddg.merge(df_iptm[['rs_id', f'delta_iptm_{tf.lower()}']],
                              on='rs_id', how='left')

    df_ddg.to_csv(OUT/'pwm_ddg_per_variant.tsv', sep='\t', index=False)

    # Calibration
    print('\n--- Calibration: PWM ΔΔG vs Boltz |Δ-ipTM| ---')
    print('(Spearman r is the headline number — DeepSeek attack #1 response)\n')
    results = []
    for tf in ['SP1','CTCF','GR','MAX']:
        c1, c2 = f'ddg_{tf.lower()}', f'delta_iptm_{tf.lower()}'
        if c2 not in df_ddg.columns:
            continue
        v = df_ddg[[c1, c2]].dropna()
        if len(v) < 10:
            print(f'  {tf}: only n={len(v)}, skip')
            continue
        rho, p_s = spearmanr(v[c1], v[c2])
        rp, p_p = pearsonr(v[c1], v[c2])
        print(f'  {tf:5s} n={len(v):3d}  Spearman r={rho:+.3f} (p={p_s:.4f})  '
              f'Pearson r={rp:+.3f} (p={p_p:.4f})')
        results.append({'tf':tf, 'n':len(v),
            'spearman_r':rho, 'spearman_p':p_s,
            'pearson_r':rp, 'pearson_p':p_p})

    if not results:
        print('\nNo Boltz data to calibrate against yet.')
        return
    df_res = pd.DataFrame(results)
    df_res.to_csv(OUT/'calibration_results.tsv', sep='\t', index=False)
    n_strong = (df_res['spearman_r'] >= 0.30).sum()
    n_partial = ((df_res['spearman_r'] >= 0.15) & (df_res['spearman_r'] < 0.30)).sum()
    if n_strong >= max(3, len(df_res)*0.75):
        v = 'CALIBRATED — keep "binding perturbation" wording'
    elif n_strong + n_partial >= len(df_res) * 0.5:
        v = 'PARTIALLY CALIBRATED — change to "Boltz |Δ-ipTM|, partially calibrated"'
    else:
        v = 'NOT CALIBRATED — change to "Boltz structural confidence change"'
    print(f'\nVerdict: {v}')
    with open(OUT/'verdict.txt', 'w') as f:
        f.write(f'{v}\n\n{df_res.to_string()}\n')

if __name__ == '__main__':
    main()
