#!/usr/bin/env python3
"""
Generic SP1 Boltz Runner
=========================
Takes any case_variants.tsv + control_variants.tsv and runs SP1 Boltz with
identical settings to the chr10 SP1 production run.

Usage:
  python sp1_boltz_runner_generic.py <case_tsv> <control_tsv> <output_dir>

Example:
  python sp1_boltz_runner_generic.py \
      /root/autodl-tmp/boltz_rerun/Wp_L3_independent/chr10_Wp_L3_case_variants.tsv \
      /root/autodl-tmp/boltz_rerun/Wp_L3_independent/chr10_Wp_L3_control_variants.tsv \
      /root/autodl-tmp/boltz_rerun/Wp_L3_independent

Settings IDENTICAL to chr10 SP1 production:
  - SP1 DBD: UniProt P08047, residues 622-707
  - Single-sequence MSA
  - --diffusion_samples 2 --recycling_steps 2 --no_kernels

Pre-registered analysis:
  - Mann-Whitney U (one-sided, case < control)
  - Cohen's d
  - Decision rule:
      d <= -0.4 AND p <= 0.05 -> STRONG REPLICATION
      d <= -0.2 AND p <= 0.20 -> WEAK REPLICATION
      d >  -0.2 OR reverse    -> NULL
"""
import os, sys, json, time, subprocess
import numpy as np
import pandas as pd
from scipy import stats

if len(sys.argv) != 4:
    print(__doc__)
    sys.exit(1)

CASE_TSV = sys.argv[1]
CTRL_TSV = sys.argv[2]
WORK_DIR = sys.argv[3]
BOLTZ_OUT = f"{WORK_DIR}/sp1_boltz_runs"
ANALYSIS_OUT = f"{WORK_DIR}/sp1_analysis.json"

SP1_DBD = ("KKKQHICHIQGCGKVYGKTSHLRAHLRWHTGERPFMCTWSYCGKRFTRSDELQRHKRTHTGEKKFAC"
           "PECPKRFMRSDHLSKHIKTHQNK")

DIFFUSION_SAMPLES = 2
RECYCLING_STEPS = 2

os.makedirs(BOLTZ_OUT, exist_ok=True)

PRE_REG_HASH = f"2026-05-09:SP1_boltz_generic:case={os.path.basename(CASE_TSV)}"
print(f"[PRE-REG] {PRE_REG_HASH}\n")

# ============================================================
# 1. Load variants
# ============================================================
cases = pd.read_csv(CASE_TSV, sep='\t')
ctrls = pd.read_csv(CTRL_TSV, sep='\t')
all_v = pd.concat([cases, ctrls], ignore_index=True)
print(f"[1/3] Loaded {len(cases)} case + {len(ctrls)} control variants")

# ============================================================
# 2. Run Boltz on REF and ALT for each variant
# ============================================================
print(f"[2/3] Running Boltz on {len(all_v)*2} variant-allele pairs ...")

def write_yaml(path, dna_seq):
    rc = dna_seq.translate(str.maketrans('ACGTN','TGCAN'))[::-1]
    with open(path, 'w') as f:
        f.write("version: 1\nsequences:\n")
        f.write(f"  - protein:\n      id: A\n      sequence: {SP1_DBD}\n      msa: empty\n")
        f.write(f"  - dna:\n      id: B\n      sequence: {dna_seq}\n")
        f.write(f"  - dna:\n      id: C\n      sequence: {rc}\n")

results = []
t0 = time.time()
n_jobs = len(all_v) * 2
done = 0

for idx, row in all_v.iterrows():
    rs = row['rs_id'].replace(':','_').replace('/','_')
    for allele, dna_col in [('REF','dna_ref'), ('ALT','dna_alt')]:
        out_subdir = f"{BOLTZ_OUT}/{rs}_{allele}_out"
        if os.path.exists(out_subdir) and any(
            'confidence' in fn for _, _, fns in os.walk(out_subdir) for fn in fns
        ):
            # Already ran -- parse existing
            pass
        else:
            os.makedirs(out_subdir, exist_ok=True)
            yaml_path = f"{BOLTZ_OUT}/{rs}_{allele}.yaml"
            write_yaml(yaml_path, row[dna_col])
            cmd = ["boltz","predict",yaml_path,"--out_dir",out_subdir,
                   "--diffusion_samples",str(DIFFUSION_SAMPLES),
                   "--recycling_steps",str(RECYCLING_STEPS),
                   "--no_kernels"]
            try:
                ret = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
                if ret.returncode != 0:
                    print(f"    {rs}_{allele} FAILED")
                    continue
            except subprocess.TimeoutExpired:
                print(f"    {rs}_{allele} TIMEOUT")
                continue

        # Parse confidence JSON
        iptm_vals = []
        for root, _, files in os.walk(out_subdir):
            for fn in files:
                if 'confidence' in fn and fn.endswith('.json'):
                    try:
                        with open(os.path.join(root, fn)) as f:
                            d = json.load(f)
                        iptm_vals.append(float(d.get('iptm', d.get('ipTM', 0))))
                    except Exception:
                        pass
        iptm = float(np.mean(iptm_vals)) if iptm_vals else float('nan')
        results.append({'rs_id':row['rs_id'],'group':row['group'],
                       'allele':allele,'iptm':iptm})
        done += 1
        if done % 10 == 0:
            elapsed = time.time() - t0
            eta = (n_jobs - done) * elapsed / done
            print(f"    {done}/{n_jobs} done ({elapsed:.0f}s, ETA {eta:.0f}s)")

results_df = pd.DataFrame(results)
results_df.to_csv(f"{WORK_DIR}/sp1_iptm.tsv", sep='\t', index=False)

# ============================================================
# 3. Pre-registered analysis
# ============================================================
print(f"\n[3/3] Pre-registered analysis ...")
pivot = results_df.pivot_table(index=['rs_id','group'],columns='allele',
                                values='iptm', aggfunc='first').reset_index()
pivot['delta'] = (pivot['REF'] - pivot['ALT']).abs()

case_d = pivot[pivot.group=='CASE']['delta'].dropna().values
ctrl_d = pivot[pivot.group=='CONTROL']['delta'].dropna().values
print(f"  case n={len(case_d)} (median |Δ-ipTM|={np.median(case_d):.4f})")
print(f"  ctrl n={len(ctrl_d)} (median |Δ-ipTM|={np.median(ctrl_d):.4f})")

if len(case_d) >= 20 and len(ctrl_d) >= 20:
    u, p_one = stats.mannwhitneyu(case_d, ctrl_d, alternative='less')
    pooled_sd = np.sqrt((np.var(case_d, ddof=1) + np.var(ctrl_d, ddof=1)) / 2)
    d = (np.mean(case_d) - np.mean(ctrl_d)) / pooled_sd if pooled_sd > 0 else 0.0

    if d <= -0.4 and p_one <= 0.05:
        verdict = "STRONG_REPLICATION"
    elif d <= -0.2 and p_one <= 0.20:
        verdict = "WEAK_REPLICATION"
    else:
        verdict = "NULL_or_REVERSE"

    print(f"\n  ============================================================")
    print(f"  RESULT")
    print(f"  ============================================================")
    print(f"  Cohen's d         = {d:+.3f}")
    print(f"  Mann-Whitney p    = {p_one:.4f} (one-sided, case < control)")
    print(f"  median case       = {np.median(case_d):.4f}")
    print(f"  median control    = {np.median(ctrl_d):.4f}")
    print(f"  ============================================================")
    print(f"  VERDICT: {verdict}")
    print(f"  ============================================================")

    out = {'pre_reg_hash':PRE_REG_HASH,
           'n_case':int(len(case_d)),'n_ctrl':int(len(ctrl_d)),
           'cohen_d':float(d),'mw_p_one_sided':float(p_one),
           'median_case':float(np.median(case_d)),'median_ctrl':float(np.median(ctrl_d)),
           'verdict':verdict}
    with open(ANALYSIS_OUT,'w') as f:
        json.dump(out, f, indent=2)
else:
    print(f"  ⚠️ insufficient: {len(case_d)} case, {len(ctrl_d)} ctrl successful Boltz runs")
