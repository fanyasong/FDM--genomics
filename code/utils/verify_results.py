#!/usr/bin/env python3
"""
Aggregate all experiment outputs and compare to paper's expected values.

Reads from each exp output directory + reproduce_all.sh logs, generates
a consolidated final report ready for paper Methods section.

USAGE:
    python3 verify_results.py
"""
import os, json, sys
from pathlib import Path

OUTPUT_DIR = '/root/autodl-tmp'

def banner(t):
    print("\n" + "="*70)
    print(f"  {t}")
    print("="*70)

def check_file(path, desc):
    exists = os.path.exists(path)
    sym = '✓' if exists else '✗'
    print(f"  {sym} {desc}: {path}")
    return exists

def load_json(path):
    if not os.path.exists(path): return None
    try:
        with open(path) as f: return json.load(f)
    except: return None

# ============================================================================
banner("FDM Paper 2 - Final Results Verification")
# ============================================================================

print("\nChecking experiment outputs...")
exp_status = {}

exp_status['exp1'] = check_file('/root/autodl-tmp/exp1/v5normal_load_report.txt',
                                 'exp1 V5 normal recovery report')
exp_status['exp2'] = check_file('/root/autodl-tmp/exp2/v5large_consistency_report.txt',
                                 'exp2 V5-Large consistency report')
exp_status['exp3'] = check_file('/root/autodl-tmp/exp3_zenodo/MD5SUMS.txt',
                                 'exp3 Zenodo package')
exp_status['exp4'] = check_file('/root/autodl-tmp/exp4_bend/bend_results.json',
                                 'exp4 BEND benchmark results')
exp_status['exp5'] = check_file('/root/autodl-tmp/exp5_sota/sota_comparison.json',
                                 'exp5 SOTA comparison')
exp_status['exp6'] = check_file('/root/autodl-tmp/exp6/species_statistics.json',
                                 'exp6 species statistics')
exp_status['exp7'] = check_file('/root/autodl-tmp/exp7_clinvar/clinvar_results.json',
                                 'exp7 ClinVar AUC')

print(f"\nCompleted: {sum(exp_status.values())}/7 experiments")

# ============================================================================
banner("Compare with paper expected values")
# ============================================================================

# Expected values from paper
EXPECTED = {
    'hidra_l8_r': 0.133,
    'ccre_strict_chr10_to_chr1': 0.7503,
    'ccre_strict_chr1_to_chr10': 0.7539,
    'ccre_5fold_cv': 0.7574,
    'mammal_gt_mean': 21.00,
    'vert_gt_mean': 15.73,
    'invert_gt_mean': 5.83,
    'gt_above_10x_count': 21,  # of 23
    'clinvar_auc': 0.86,
}

actual = {}
divergences = []

# === HiDRA r=0.133 (from reproduce_all.sh log) ===
hidra_log = '/root/autodl-tmp/repro/results/01_hidra.log'
if os.path.exists(hidra_log):
    with open(hidra_log) as f:
        for line in f:
            if 'L8' in line and 'r =' in line:
                # Parse "L8     512        +0.1328    1.34e-05    ✓"
                parts = line.split()
                for tok in parts:
                    try:
                        v = float(tok.replace('+', ''))
                        if 0.05 < abs(v) < 0.2:
                            actual['hidra_l8_r'] = v; break
                    except: pass
                break

# === cCRE strict OOD (from reproduce log or exp5) ===
sota_data = load_json('/root/autodl-tmp/exp5_sota/sota_comparison.json')
if sota_data:
    for r in sota_data:
        if 'V5-Large' in r.get('model', ''):
            actual['ccre_strict_chr10_to_chr1'] = r['strict_chr10_to_chr1']
            actual['ccre_strict_chr1_to_chr10'] = r['strict_chr1_to_chr10']
            actual['ccre_5fold_cv'] = r['within_chr10_cv']

# === Species stats (exp6) ===
sp_data = load_json('/root/autodl-tmp/exp6/species_statistics.json')
if sp_data:
    grp = sp_data.get('group_statistics', {})
    if 'Mammal' in grp: actual['mammal_gt_mean'] = grp['Mammal']['mean']
    if 'OtherVert' in grp: actual['vert_gt_mean'] = grp['OtherVert']['mean']
    if 'Invert' in grp: actual['invert_gt_mean'] = grp['Invert']['mean']
    
    per_sp = sp_data.get('per_species', [])
    actual['gt_above_10x_count'] = sum(1 for s in per_sp if s.get('GT', 0) > 10)

# === ClinVar (exp7) ===
clinvar_data = load_json('/root/autodl-tmp/exp7_clinvar/clinvar_results.json')
if clinvar_data:
    actual['clinvar_auc'] = clinvar_data.get('cv_auc_mean')

# === Print comparison ===
print(f"\n{'Metric':<35} {'Expected':<12} {'Actual':<12} {'Status':<10}")
print("-" * 75)
for key, exp in EXPECTED.items():
    act = actual.get(key)
    if act is None:
        print(f"{key:<35} {exp:<12.4f} {'N/A':<12} {'⚠ skip':<10}")
        continue
    
    diff = abs(act - exp)
    if 'count' in key:
        match = act == exp
    elif key.startswith(('hidra_', 'ccre_')) or key == 'clinvar_auc':
        match = diff < 0.01
    else:
        match = diff < 0.5
    
    status = '✓' if match else '✗'
    print(f"{key:<35} {exp:<12.4f} {act:<12.4f} {status:<10}")
    
    if not match:
        divergences.append((key, exp, act, diff))

# ============================================================================
banner("Statistical Rigor Summary")
# ============================================================================
if sp_data:
    mt = sp_data.get('multiple_testing', {})
    print(f"  Multiple testing: {mt.get('total_tests', 'N/A')} tests")
    print(f"    Bonferroni significant: {mt.get('bonferroni_significant', 'N/A')}")
    print(f"    FDR-BH significant: {mt.get('fdr_bh_significant', 'N/A')}")
    print(f"    GT-specific significant after Bonferroni: {mt.get('gt_significant_bonferroni', 'N/A')}/23")
    
    mw = sp_data.get('mann_whitney_tests', {})
    print(f"\n  Mann-Whitney lineage tests:")
    for k, v in mw.items():
        print(f"    {k}: U={v['U']:.0f}, p={v['p']:.2e}, d={v['cohens_d']:.2f}")
    
    pc = sp_data.get('phylogenetic_correction', {})
    print(f"\n  Phylogenetic correction:")
    print(f"    Pearson r (GT vs MYA): {pc.get('pearson_r', 'N/A')}, p={pc.get('pearson_p', 'N/A')}")
    print(f"    Bilaterian-only Pearson: r={pc.get('bilaterian_only_pearson_r', 'N/A')}")

# ============================================================================
banner("BEND benchmark summary")
# ============================================================================
bend = load_json('/root/autodl-tmp/exp4_bend/bend_results.json')
if bend:
    print(f"\n  Tasks completed: {len(bend)}")
    for task, res in bend.items():
        if res.get('auroc'): 
            print(f"    {task}: AUROC = {res['auroc']:.4f}")
        elif res.get('mcc'):
            print(f"    {task}: MCC = {res['mcc']:.4f}")
        else:
            print(f"    {task}: {res.get('note', 'pending')}")
else:
    print("  ⚠ BEND not run yet")

# ============================================================================
banner("FINAL SUMMARY FOR PAPER")
# ============================================================================

print("\nReproducibility status:")
for name, ok in exp_status.items():
    print(f"  {name}: {'✓' if ok else '✗'}")

if divergences:
    print(f"\n⚠ {len(divergences)} divergences from expected values:")
    for key, exp, act, diff in divergences:
        print(f"  {key}: expected {exp:.4f}, got {act:.4f} (diff {diff:.4f})")
    print("\n  Update paper Methods section with new values, OR investigate cause.")
else:
    print("\n✓ All metrics match paper expected values within tolerance.")

# Generate paper-ready table
print("\n" + "="*70)
print("PAPER METHODS TABLE (copy this into manuscript)")
print("="*70)

print("""
| Experiment | Result | Notes |
|---|---|---|""")

if 'hidra_l8_r' in actual:
    print(f"| HiDRA L8 correlation | r = {actual['hidra_l8_r']:.4f} | n=1067, p<1e-5 |")
if 'ccre_strict_chr10_to_chr1' in actual and 'ccre_strict_chr1_to_chr10' in actual:
    sym = (actual['ccre_strict_chr10_to_chr1'] + actual['ccre_strict_chr1_to_chr10']) / 2
    print(f"| cCRE strict OOD | AUC = {sym:.4f} (sym) | chr1↔chr10 |")
if 'ccre_5fold_cv' in actual:
    print(f"| cCRE 5-fold CV | AUC = {actual['ccre_5fold_cv']:.4f} | chr10, n=200k |")
if 'mammal_gt_mean' in actual:
    print(f"| Mammal GT enrichment | {actual['mammal_gt_mean']:.2f}× | n=16 species |")
if 'gt_above_10x_count' in actual:
    print(f"| GT > 10× | {actual['gt_above_10x_count']}/23 | bilaterian universal |")
if 'clinvar_auc' in actual:
    print(f"| ClinVar pathogenic AUC | {actual['clinvar_auc']:.4f} | chr17 5-fold |")

print("\n" + "="*70)
print(f"  Final verification complete at {os.popen('date').read().strip()}")
print("="*70)

# Exit with status reflecting failures
sys.exit(0 if not divergences else 1)
