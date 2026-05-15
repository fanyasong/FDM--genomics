#!/usr/bin/env python3
"""Test if V5 robustness is INDEPENDENT of phyloP conservation.

If V5 case < control even within phyloP strata -> V5 provides 
information beyond evolutionary conservation -> NM-defendable claim.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy import stats

OUT_DIR = Path('/root/autodl-tmp/boltz_rerun')
PHYLOP_BW = Path('/root/autodl-fs/phyloP.bw')
CHROM = 'chr10'

def log(m): print(m, flush=True)

def load_phylop_chr10():
    import pyBigWig
    bw = pyBigWig.open(str(PHYLOP_BW))
    arr = np.array(bw.values(CHROM, 0, bw.chroms()[CHROM]), dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0)
    bw.close()
    return arr

def main():
    log('='*70)
    log('Phylo-controlled V5 robustness test')
    log('='*70)
    
    # Load all variants with their results
    results = []
    for vd in (OUT_DIR / 'variants').glob('*/result.json'):
        try: results.append(json.load(open(vd)))
        except: pass
    
    if not results:
        log('No results yet'); return
    
    # Get phyloP for each variant
    log('Loading phyloP...')
    phylop = load_phylop_chr10()
    log(f'phyloP loaded: {phylop.shape}')
    
    enriched = []
    for r in results:
        if r.get('abs_delta_iptm') is None: continue
        pos = r['pos'] - 1
        if 0 <= pos < len(phylop):
            r['phylop'] = float(phylop[pos])
            enriched.append(r)
    log(f'Enriched {len(enriched)} variants with phyloP')
    
    # Stratify by phyloP terciles
    pp_vals = np.array([r['phylop'] for r in enriched])
    log(f'\nphyloP distribution: min={pp_vals.min():.2f}, max={pp_vals.max():.2f}, '
        f'median={np.median(pp_vals):.2f}')
    log(f'  p33={np.percentile(pp_vals, 33):.2f}, p67={np.percentile(pp_vals, 67):.2f}')
    
    p33 = np.percentile(pp_vals, 33)
    p67 = np.percentile(pp_vals, 67)
    
    log('\n=== Stratified Analysis ===')
    for stratum_name, lo, hi in [
        ('LOW phyloP (neutral)', -100, p33),
        ('MID phyloP', p33, p67),
        ('HIGH phyloP (conserved)', p67, 100),
    ]:
        in_stratum = [r for r in enriched if lo <= r['phylop'] < hi]
        case_d = [r['abs_delta_iptm'] for r in in_stratum if r['group']=='CASE']
        ctrl_d = [r['abs_delta_iptm'] for r in in_stratum if r['group']=='CONTROL']
        log(f'\n--- {stratum_name} (phyloP {lo:.2f} to {hi:.2f}) ---')
        log(f'  case  n={len(case_d)}, ctrl n={len(ctrl_d)}')
        if len(case_d) >= 3 and len(ctrl_d) >= 3:
            log(f'  median case={np.median(case_d):.4f}, ctrl={np.median(ctrl_d):.4f}')
            log(f'  mean   case={np.mean(case_d):.4f}, ctrl={np.mean(ctrl_d):.4f}')
            try:
                u, p_lt = stats.mannwhitneyu(case_d, ctrl_d, alternative='less')
                log(f'  M-W (case<ctrl): U={u:.0f}, p={p_lt:.4f}')
            except: pass
    
    # Pooled but covariate-adjusted: linear model
    log('\n=== Linear model: |Δ-ipTM| ~ V5_group + phyloP ===')
    from scipy.stats import linregress
    is_case = np.array([1.0 if r['group']=='CASE' else 0.0 for r in enriched])
    pp = np.array([r['phylop'] for r in enriched])
    y = np.array([r['abs_delta_iptm'] for r in enriched])
    
    # Multivariate regression via numpy
    X = np.column_stack([np.ones(len(y)), is_case, pp])
    try:
        beta, residuals, rank, sv = np.linalg.lstsq(X, y, rcond=None)
        # Standard error via residual variance
        n = len(y); p_param = X.shape[1]
        if n > p_param:
            yhat = X @ beta
            sigma2 = np.sum((y - yhat)**2) / (n - p_param)
            cov = sigma2 * np.linalg.inv(X.T @ X)
            se = np.sqrt(np.diag(cov))
            t_stats = beta / se
            from scipy.stats import t as t_dist
            p_vals = 2 * (1 - t_dist.cdf(np.abs(t_stats), df=n - p_param))
            
            log(f'  intercept: β={beta[0]:.4f} (SE={se[0]:.4f}, p={p_vals[0]:.4f})')
            log(f'  is_case:   β={beta[1]:.4f} (SE={se[1]:.4f}, p={p_vals[1]:.4f})')
            log(f'    -> "V5 case effect AFTER controlling phyloP"')
            log(f'  phyloP:    β={beta[2]:.4f} (SE={se[2]:.4f}, p={p_vals[2]:.4f})')
            log(f'    -> "phyloP effect AFTER controlling V5 group"')
            
            log('\n*** KEY RESULT ***')
            if p_vals[1] < 0.05 and beta[1] < 0:
                log(f'V5 group effect SIGNIFICANT after phyloP control (p={p_vals[1]:.4f})')
                log('  -> V5 robustness is INDEPENDENT of phyloP conservation')
                log('  -> NM-defendable claim: V5 provides orthogonal information')
            elif p_vals[2] < 0.05 and p_vals[1] >= 0.05:
                log(f'V5 effect explained by phyloP (V5 p={p_vals[1]:.3f}, phyloP p={p_vals[2]:.3f})')
                log('  -> V5 may be redundant with conservation')
            else:
                log(f'V5 p={p_vals[1]:.3f}, phyloP p={p_vals[2]:.3f}')
                log('  -> Need more samples to disentangle')
    except Exception as e:
        log(f'Regression failed: {e}')
    
    # Save full table for paper supplement
    out = {'enriched_variants': [{
        'rs_id': r['rs_id'], 'group': r['group'], 'pos': r['pos'],
        'v5_score': r['v5_score'], 'phylop': r['phylop'],
        'abs_delta_iptm': r['abs_delta_iptm'],
    } for r in enriched]}
    json.dump(out, open(OUT_DIR / 'phylop_stratified_data.json', 'w'), indent=2)
    log(f'\nWrote phylop_stratified_data.json ({len(enriched)} variants)')

if __name__ == '__main__':
    main()
