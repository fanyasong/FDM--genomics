#!/usr/bin/env python3
"""
chr1 SP1 Boltz Runner — Pre-Registered Replication
====================================================
Runs Boltz-2 protein-DNA structure prediction on the chr1 SP1 case-control
variant set produced by chr1_sp1_select_variants.py.

Settings IDENTICAL to chr10 SP1 runner (frozen):
    - SP1 DBD: UniProt P08047, residues 622-707
    - Single-sequence MSA
    - --diffusion_samples 2
    - --recycling_steps 2
    - --no_kernels (RTX 5090 sm_120 incompatibility)

Pre-registered analysis (frozen):
    Primary: Mann-Whitney U one-sided (case < control) on |Δ-ipTM|
    Secondary: Cohen's d
    Decision rule: see chr1_sp1_select_variants.py

Expected runtime: 60 variants × 2 alleles × 4 structures × ~42 s ≈ 50 min on RTX 5090.
"""

import os, sys, json, time, subprocess
import numpy as np
import pandas as pd
from scipy import stats

# ============================================================
PRE_REG_HASH = "2026-05-09:chr1_SP1_replication_run:diffusion_samples=2"
print(f"[PRE-REG] {PRE_REG_HASH}")

# ============================================================
# CONFIG
# ============================================================
WORK_DIR     = "/root/autodl-tmp/boltz_rerun/chr1_replication"
CASE_TSV     = f"{WORK_DIR}/chr1_case_variants.tsv"
CTRL_TSV     = f"{WORK_DIR}/chr1_control_variants.tsv"
BOLTZ_OUT    = f"{WORK_DIR}/sp1_boltz_chr1"
ANALYSIS_OUT = f"{WORK_DIR}/sp1_chr1_analysis.json"

# SP1 DBD sequence (UniProt P08047, residues 622-707, 86 aa)
SP1_DBD = (
    "KKKQHICHIQGCGKVYGKTSHLRAHLRWHTGERPFMCTWSYCGKRFTRSDELQRHKRTHTGEKKFAC"
    "PECPKRFMRSDHLSKHIKTHQNK"
)

DIFFUSION_SAMPLES = 2
RECYCLING_STEPS   = 2

os.makedirs(BOLTZ_OUT, exist_ok=True)

# ============================================================
# 1. LOAD VARIANTS
# ============================================================
print(f"[1/4] Loading variants ...")
cases = pd.read_csv(CASE_TSV, sep='\t')
ctrls = pd.read_csv(CTRL_TSV, sep='\t')
all_v = pd.concat([cases, ctrls], ignore_index=True)
print(f"  total variants: {len(all_v)} ({len(cases)} cases, {len(ctrls)} controls)")

# ============================================================
# 2. WRITE BOLTZ YAML INPUTS
# ============================================================
print(f"[2/4] Writing Boltz YAML inputs ...")

def write_yaml(yaml_path, dna_seq, allele_label):
    """Write Boltz-2 YAML for SP1 DBD + dsDNA complex."""
    rev_comp = dna_seq.translate(str.maketrans('ACGTN', 'TGCAN'))[::-1]
    with open(yaml_path, 'w') as f:
        f.write(f"version: 1\n")
        f.write(f"sequences:\n")
        f.write(f"  - protein:\n")
        f.write(f"      id: A\n")
        f.write(f"      sequence: {SP1_DBD}\n")
        f.write(f"      msa: empty\n")
        f.write(f"  - dna:\n")
        f.write(f"      id: B\n")
        f.write(f"      sequence: {dna_seq}\n")
        f.write(f"  - dna:\n")
        f.write(f"      id: C\n")
        f.write(f"      sequence: {rev_comp}\n")

job_list = []
for idx, row in all_v.iterrows():
    rs = row['rs_id'].replace(':', '_')
    for allele, dna_col in [('REF', 'dna_ref'), ('ALT', 'dna_alt')]:
        yaml_path = f"{BOLTZ_OUT}/{rs}_{allele}.yaml"
        write_yaml(yaml_path, row[dna_col], allele)
        job_list.append({
            'rs_id': row['rs_id'], 'group': row['group'],
            'allele': allele, 'yaml': yaml_path,
            'pos': row['pos'], 'ref': row['ref'], 'alt': row['alt'],
        })

print(f"  wrote {len(job_list)} YAML inputs")

# ============================================================
# 3. RUN BOLTZ
# ============================================================
print(f"[3/4] Running Boltz on {len(job_list)} variant-allele pairs ...")
print(f"  expected wall time: {len(job_list) * 42 / 60:.0f} minutes")

results = []
t0 = time.time()
for i, job in enumerate(job_list):
    out_subdir = f"{BOLTZ_OUT}/{job['rs_id'].replace(':','_')}_{job['allele']}_out"
    os.makedirs(out_subdir, exist_ok=True)
    cmd = [
        "boltz", "predict", job['yaml'],
        "--out_dir", out_subdir,
        "--diffusion_samples", str(DIFFUSION_SAMPLES),
        "--recycling_steps", str(RECYCLING_STEPS),
        "--no_kernels",
    ]
    try:
        ret = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if ret.returncode != 0:
            print(f"    {i+1}/{len(job_list)} FAILED: {ret.stderr[:200]}")
            continue
    except subprocess.TimeoutExpired:
        print(f"    {i+1}/{len(job_list)} TIMEOUT")
        continue

    # Parse confidence JSON for ipTM
    conf_files = []
    for root, dirs, files in os.walk(out_subdir):
        for fn in files:
            if 'confidence' in fn and fn.endswith('.json'):
                conf_files.append(os.path.join(root, fn))
    iptm_vals = []
    for cf in conf_files:
        try:
            with open(cf) as f:
                d = json.load(f)
            iptm_vals.append(float(d.get('iptm', d.get('ipTM', 0.0))))
        except Exception:
            pass
    iptm_mean = float(np.mean(iptm_vals)) if iptm_vals else float('nan')

    results.append({
        'rs_id': job['rs_id'], 'group': job['group'],
        'allele': job['allele'], 'iptm': iptm_mean,
    })

    if (i + 1) % 10 == 0:
        elapsed = time.time() - t0
        eta = (len(job_list) - i - 1) * elapsed / (i + 1)
        print(f"    {i+1}/{len(job_list)} done ({elapsed:.0f}s elapsed, {eta:.0f}s ETA)")

results_df = pd.DataFrame(results)
results_df.to_csv(f"{WORK_DIR}/sp1_chr1_iptm.tsv", sep='\t', index=False)

# ============================================================
# 4. PRE-REGISTERED STATISTICAL ANALYSIS
# ============================================================
print(f"[4/4] Pre-registered statistical analysis ...")

pivot = results_df.pivot_table(index=['rs_id','group'], columns='allele',
                                values='iptm', aggfunc='first').reset_index()
pivot['delta'] = (pivot['REF'] - pivot['ALT']).abs()

case_d = pivot[pivot.group == 'CASE']['delta'].dropna().values
ctrl_d = pivot[pivot.group == 'CONTROL']['delta'].dropna().values
print(f"  case n={len(case_d)} (median={np.median(case_d):.4f})")
print(f"  ctrl n={len(ctrl_d)} (median={np.median(ctrl_d):.4f})")

if len(case_d) >= 20 and len(ctrl_d) >= 20:
    u, p_one = stats.mannwhitneyu(case_d, ctrl_d, alternative='less')
    pooled_sd = np.sqrt((np.var(case_d, ddof=1) + np.var(ctrl_d, ddof=1)) / 2)
    d = (np.mean(case_d) - np.mean(ctrl_d)) / pooled_sd if pooled_sd > 0 else 0.0

    # Decision rule (frozen)
    if d <= -0.4 and p_one <= 0.05:
        verdict = "STRONG_REPLICATION"
        action = "Write to paper Fig 5 + cover letter line 5b."
    elif d <= -0.2 and p_one <= 0.20:
        verdict = "WEAK_REPLICATION"
        action = "Add as a brief supplementary note (S31)."
    else:
        verdict = "NULL_or_REVERSE"
        action = "Exclude from paper. Document in lab notebook for reviewer rebuttal stage."

    print(f"\n  ============================================================")
    print(f"  chr1 SP1 REPLICATION RESULT")
    print(f"  ============================================================")
    print(f"  Cohen's d         = {d:+.3f}")
    print(f"  Mann-Whitney p    = {p_one:.4f} (one-sided, case < control)")
    print(f"  median case       = {np.median(case_d):.4f}")
    print(f"  median control    = {np.median(ctrl_d):.4f}")
    print(f"  ============================================================")
    print(f"  VERDICT: {verdict}")
    print(f"  ACTION:  {action}")
    print(f"  ============================================================")

    out = {
        'pre_reg_hash': PRE_REG_HASH,
        'n_case': int(len(case_d)),
        'n_ctrl': int(len(ctrl_d)),
        'cohen_d': float(d),
        'mw_p_one_sided': float(p_one),
        'median_case': float(np.median(case_d)),
        'median_ctrl': float(np.median(ctrl_d)),
        'verdict': verdict,
        'action': action,
    }
    with open(ANALYSIS_OUT, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"  Results saved to {ANALYSIS_OUT}")
else:
    print(f"  ⚠️ Insufficient successful Boltz runs ({len(case_d)} case, {len(ctrl_d)} ctrl)")
    print(f"  Inspect {BOLTZ_OUT}/ and re-run failed jobs before analysis.")
