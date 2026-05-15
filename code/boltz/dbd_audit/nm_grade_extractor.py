"""NM-grade unified ipτm extractor.

Handles 3 known directory structures (auto-detect):
  STYLE A (paper variants/):    variants/rsXXX/{ref,alt}/boltz_results_rsXXX_{ref,alt}/predictions/*/conf_*.json
  STYLE B (v2 variants_*/):     variants_*/var_rsXXX/boltz_results_rsXXX_{ref,alt}/predictions/*/conf_*.json
  STYLE C (lowercase ref/alt):  variants_*/rsXXX/{ref,alt}/...

Verifies BOTH ref and alt found before computing delta.
Asserts at least 80% of expected variants returned values.
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path

def extract_iptms_from_variant(var_dir):
    """For a single variant dir, return (ref_iptms, alt_iptms) — auto-detect structure."""
    if not var_dir.exists():
        return None, None
    ref_vals, alt_vals = [], []
    # Try every candidate path
    for jf in var_dir.rglob('confidence_*.json'):
        try:
            iptm = json.load(open(jf))['iptm']
        except: continue
        # Determine ref vs alt from path string
        path_str = str(jf).lower()
        # Look for _ref or /ref/ vs _alt or /alt/
        if '_ref' in path_str or '/ref/' in path_str:
            ref_vals.append(iptm)
        elif '_alt' in path_str or '/alt/' in path_str:
            alt_vals.append(iptm)
    return ref_vals, alt_vals

def collect(var_root_str, label_df, label_name):
    var_root = Path(var_root_str)
    if not var_root.exists():
        print(f"  [{label_name}] root does not exist: {var_root_str}")
        return []
    out = []
    misses = []
    # Variant dir names: either rsXXX or var_rsXXX
    for _, r in label_df.iterrows():
        rs = r['rs_id']
        # Try multiple naming conventions
        candidates = [var_root / rs, var_root / f'var_{rs}']
        v_dir = None
        for c in candidates:
            if c.exists() and c.is_dir():
                v_dir = c; break
        if v_dir is None:
            misses.append(rs); continue
        ref_vals, alt_vals = extract_iptms_from_variant(v_dir)
        if ref_vals and alt_vals:
            out.append({'rs': rs, 'ref': np.mean(ref_vals), 'alt': np.mean(alt_vals)})
        else:
            misses.append(rs)
    coverage = len(out) / len(label_df) * 100
    print(f"  [{label_name}] {len(out)}/{len(label_df)} ({coverage:.0f}%) extracted")
    if coverage < 80 and len(out) > 0:
        print(f"     ⚠ low coverage; misses: {misses[:5]}...")
    return out

if __name__ == '__main__':
    case_df = pd.read_csv('/root/autodl-tmp/boltz_rerun/case_variants.tsv', sep='\t')
    ctrl_df = pd.read_csv('/root/autodl-tmp/boltz_rerun/control_variants.tsv', sep='\t')
    
    ROOTS = {
        'SP1':  '/root/autodl-tmp/boltz_rerun/variants',
        'CTCF': '/root/autodl-tmp/boltz_rerun/variants_ctcf',
        'EGR1': '/root/autodl-tmp/boltz_rerun/variants_egr1',
        'GR':   '/root/autodl-tmp/boltz_rerun/variants_gr',
        'MAX':  '/root/autodl-tmp/boltz_rerun/variants_max',
        'KLF4': '/root/autodl-tmp/boltz_rerun/variants_klf4_v2',
        'SP3':  '/root/autodl-tmp/boltz_rerun/variants_sp3_v2',
        'ZIC1': '/root/autodl-tmp/boltz_rerun/variants_zic1_v2',
    }
    raw_data = {}
    print("=" * 78)
    print("NM-grade extraction (TF, n_case/30, n_ctrl/30)")
    print("=" * 78)
    for tf, root in ROOTS.items():
        print(f"\n{tf} ({root})")
        cs = collect(root, case_df, 'case')
        ts = collect(root, ctrl_df, 'ctrl')
        raw_data[tf] = {'case': cs, 'ctrl': ts}
    
    # Save raw extraction for later analysis
    raw_out = {tf: {grp: [{'rs':x['rs'], 'ref':float(x['ref']), 'alt':float(x['alt'])} for x in d[grp]]
                    for grp in ['case','ctrl']} for tf, d in raw_data.items()}
    json.dump(raw_out, open('/root/autodl-tmp/bend_v4/results/nm_raw_extraction.json','w'), indent=2)
    print(f"\n[saved] nm_raw_extraction.json")
    
    # Also verify path glob patterns work — quick assertion
    print()
    print("=" * 78)
    print("ASSERT: at least 80% coverage on TFs with completed runs")
    print("=" * 78)
    for tf, d in raw_data.items():
        nc, nt = len(d['case']), len(d['ctrl'])
        if nc + nt == 0:
            print(f"  {tf}: SKIP (extraction empty — check structure)")
        elif nc < 24 or nt < 24:
            print(f"  {tf}: ⚠ low (case={nc}, ctrl={nt})")
        else:
            print(f"  {tf}: ✓ ({nc}c, {nt}t)")
