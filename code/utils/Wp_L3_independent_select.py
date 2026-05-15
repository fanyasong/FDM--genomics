#!/usr/bin/env python3
"""
W_p[L3] Independent Case-Control Selector — Pre-Registered Test
================================================================
Critical reviewer concern: V5 case-control finding may be specific to
hidden_norm channel choice. W_p[L11] is highly correlated (r=0.83) with
hidden_norm[L11], so it does not constitute an independent test.

W_p[L3] is the most decorrelated channel that still showed concordant
direction in S30.2 (r = 0.32 with hidden_norm[L11], d = +0.73, p = 0.008
on the existing variant set).

This script: select an INDEPENDENT 30+30 case-control set using W_p[L3]
top 1% / non-top 5% as the score, with the same GC/AF matching protocol.

Pre-registered hypothesis (frozen 2026-05-09):
  H_indep: SP1 |Δ-ipTM| reduction in W_p[L3]-selected cases vs controls
           will replicate the hidden_norm[L11] finding.

Decision rule (frozen):
  d <= -0.4 AND p <= 0.05  -> STRONG INDEPENDENT REPLICATION
  d <= -0.2 AND p <= 0.20  -> WEAK INDEPENDENT REPLICATION
  d >  -0.2 OR reverse     -> NULL (channel-specific finding)

Output: chr10_Wp_L3_case_variants.tsv, chr10_Wp_L3_control_variants.tsv
"""
import os, sys, time, gzip, re
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd

PRE_REG_HASH = "2026-05-09:Wp_L3_independent_selection:N=30+30:GC+AF_matched"
print(f"[PRE-REG] {PRE_REG_HASH}")

ATLAS = "/root/autodl-tmp/exp3_zenodo/atlases/V5_LARGE_12L_ALL_SIGNALS_chr10_layers0_3_6_11.npz"
FASTA = "/root/autodl-tmp/fasta/chr10.fa"
GNOMAD = "/root/autodl-fs/gnomad/gnomad_v3.1.2_chr10.vcf.bgz"
OUT_DIR = "/root/autodl-tmp/boltz_rerun/Wp_L3_independent"
N_CASES = 30
N_CTRLS = 30
WIN = 200
DNA_FLANK = 20
MIN_AF = 0.01
GC_TOL = 0.02
AF_TOL = 0.005
SEED = 42
RNG = np.random.default_rng(SEED)

os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================
# 1. Load atlas — W_p at layer 3
# ============================================================
print("[1/5] Loading atlas — W_p[L3] (channel index 2, layer index 1) ...")
atlas = np.load(ATLAS)
target_layers = list(atlas['target_layers'])  # [0,3,6,11]
signal_names = list(atlas['signal_names'])      # ['hidden_norm','surprise','W_p','KL']
ci_Wp = signal_names.index('W_p')  # =2
li_L3 = target_layers.index(3)     # =1
sig = atlas['signal'][ci_Wp, li_L3, :].astype(np.float32)  # W_p at L3
chrom_len = len(sig)
print(f"  W_p[L3]: mean={sig.mean():.4f}, std={sig.std():.4f}, range [{sig.min():.4f},{sig.max():.4f}]")

# Bin into 200bp non-overlapping
n_bins = chrom_len // WIN
W_p_L3_bins = sig[:n_bins*WIN].reshape(n_bins, WIN).mean(axis=1)
print(f"  n_bins (200bp): {n_bins:,}; W_p_L3 bin mean={W_p_L3_bins.mean():.4f}")

# Same telomere/centromere exclusion as chr10
def safe_bin(b):
    pos = b * WIN
    if pos < 10_000_000: return False
    if pos > chrom_len - 10_000_000: return False
    if 38_000_000 < pos < 42_000_000: return False  # chr10 centromere
    return True

# Top 1% / non-top 5% on W_p[L3]
top_1pc = np.percentile(W_p_L3_bins, 99.0)
top_5pc = np.percentile(W_p_L3_bins, 95.0)
print(f"  W_p[L3] top-1% threshold: {top_1pc:.4f}")
print(f"  W_p[L3] top-5% threshold: {top_5pc:.4f}")

case_bin_pool = [b for b in range(n_bins) if W_p_L3_bins[b] >= top_1pc and safe_bin(b)]
ctrl_bin_pool = [b for b in range(n_bins) if W_p_L3_bins[b] < top_5pc and safe_bin(b)]
print(f"  case bin pool: {len(case_bin_pool):,}, ctrl bin pool: {len(ctrl_bin_pool):,}")

# ============================================================
# 2. Setup VCF + fasta
# ============================================================
print("[2/5] Setting up VCF + fasta ...")
import pysam
fa = pysam.FastaFile(FASTA)
vcf = pysam.VariantFile(GNOMAD)

POPULATIONS = ['afr','amr','asj','eas','fin','nfe','sas','mid']
SP1_MOTIF = re.compile(r'GGG[CG]GG|CCC[CG]CC')

def get_af(rec):
    afs = []
    for k in ['AF_afr','AF_amr','AF_eas','AF_nfe','AF_sas','AF_asj','AF_fin','AF_mid']:
        v = rec.info.get(k)
        if v is None: continue
        if isinstance(v, tuple): afs.extend(float(x) for x in v if x is not None)
        else: afs.append(float(v))
    return (max(afs) if afs else 0.0,
            float(np.std(afs)) if len(afs) >= 4 else 1.0)

def extract_dna(pos, ref, alt):
    s = pos - 1 - DNA_FLANK
    e = pos - 1 + DNA_FLANK + 1
    seq = fa.fetch("chr10", s, e).upper()
    if len(seq) != 2*DNA_FLANK + 1: return None
    if seq[DNA_FLANK] != ref: return None
    dna_alt = seq[:DNA_FLANK] + alt + seq[DNA_FLANK+1:]
    rc = str.maketrans('ACGTN', 'TGCAN')
    return seq, dna_alt, seq.translate(rc)[::-1], dna_alt.translate(rc)[::-1]

def gc_of(s): return (s.count('G') + s.count('C')) / max(len(s), 1)

# ============================================================
# 3. Scan case bins
# ============================================================
print("[3/5] Scanning case bins ...")
case_pool = []
t0 = time.time()
for i, b in enumerate(case_bin_pool):
    s, e = b*WIN, (b+1)*WIN
    try:
        for rec in vcf.fetch("chr10", s, e):
            if rec.filter.keys() and 'PASS' not in rec.filter.keys(): continue
            if rec.alts is None or len(rec.alts) != 1: continue
            ref, alt = rec.ref, rec.alts[0]
            if len(ref) != 1 or len(alt) != 1: continue
            af, af_std = get_af(rec)
            if af < MIN_AF or af_std >= 0.05: continue
            dna = extract_dna(rec.pos, ref, alt)
            if dna is None: continue
            dr, da, drrc, darc = dna
            case_pool.append({
                'rs_id': rec.id or f"chr10_{rec.pos}_{ref}_{alt}",
                'chrom': 'chr10', 'pos': rec.pos, 'ref': ref, 'alt': alt,
                'v5_score': float(W_p_L3_bins[b]), 'gc': gc_of(dr),
                'af_max': af, 'af_std': af_std,
                'in_sp1_motif': bool(SP1_MOTIF.search(dr) or SP1_MOTIF.search(drrc)),
                'dna_ref': dr, 'dna_alt': da,
                'dna_ref_rc': drrc, 'dna_alt_rc': darc,
            })
    except (ValueError, KeyError):
        continue
    if (i+1) % 200 == 0:
        print(f"    case bin {i+1}/{len(case_bin_pool)} -- {len(case_pool)} candidates ({time.time()-t0:.0f}s)")
print(f"  total case candidates: {len(case_pool)}")

# ============================================================
# 4. Scan control bins (sample to save time)
# ============================================================
print("[4/5] Scanning control bins (sampled)...")
ctrl_sample = RNG.choice(ctrl_bin_pool, size=min(20_000, len(ctrl_bin_pool)), replace=False)
ctrl_pool = []
t0 = time.time()
for i, b in enumerate(ctrl_sample):
    s, e = b*WIN, (b+1)*WIN
    try:
        for rec in vcf.fetch("chr10", s, e):
            if rec.filter.keys() and 'PASS' not in rec.filter.keys(): continue
            if rec.alts is None or len(rec.alts) != 1: continue
            ref, alt = rec.ref, rec.alts[0]
            if len(ref) != 1 or len(alt) != 1: continue
            af, af_std = get_af(rec)
            if af < MIN_AF or af_std >= 0.05: continue
            dna = extract_dna(rec.pos, ref, alt)
            if dna is None: continue
            dr, da, drrc, darc = dna
            ctrl_pool.append({
                'rs_id': rec.id or f"chr10_{rec.pos}_{ref}_{alt}",
                'chrom': 'chr10', 'pos': rec.pos, 'ref': ref, 'alt': alt,
                'v5_score': float(W_p_L3_bins[b]), 'gc': gc_of(dr),
                'af_max': af, 'af_std': af_std,
                'in_sp1_motif': bool(SP1_MOTIF.search(dr) or SP1_MOTIF.search(drrc)),
                'dna_ref': dr, 'dna_alt': da,
                'dna_ref_rc': drrc, 'dna_alt_rc': darc,
            })
    except (ValueError, KeyError):
        continue
    if (i+1) % 2000 == 0:
        print(f"    ctrl bin {i+1}/{len(ctrl_sample)} -- {len(ctrl_pool)} candidates ({time.time()-t0:.0f}s)")
print(f"  total ctrl candidates: {len(ctrl_pool)}")

# ============================================================
# 5. Match cases to controls
# ============================================================
print("[5/5] Matching ...")
# Important: ensure these are NOT the same variants as the original chr10 case_variants.tsv
old_case = pd.read_csv("/root/autodl-tmp/boltz_rerun/case_variants.tsv", sep='\t')
old_ctrl = pd.read_csv("/root/autodl-tmp/boltz_rerun/control_variants.tsv", sep='\t')
old_rsids = set(old_case['rs_id']).union(old_ctrl['rs_id'])

case_df = pd.DataFrame(case_pool)
case_df = case_df[~case_df['rs_id'].isin(old_rsids)]
case_df = case_df.sort_values('v5_score', ascending=False).reset_index(drop=True)

ctrl_df = pd.DataFrame(ctrl_pool)
ctrl_df = ctrl_df[~ctrl_df['rs_id'].isin(old_rsids)].reset_index(drop=True)

print(f"  case after exclusion of old set: {len(case_df)}")
print(f"  ctrl after exclusion of old set: {len(ctrl_df)}")

# Need a meaningful gap (analogue of MIN_V5_GAP=7 for hidden_norm)
# W_p range is [0,1] so MIN_V5_GAP for W_p_L3 = top1% - top5%
gap = top_1pc - top_5pc
print(f"  W_p[L3] gap (top1% - top5%): {gap:.4f}")

selected_cases, selected_ctrls = [], []
ctrl_used = set()
for _, c in case_df.iterrows():
    if len(selected_cases) >= N_CASES: break
    mask = (
        (ctrl_df['gc'] >= c['gc'] - GC_TOL) & (ctrl_df['gc'] <= c['gc'] + GC_TOL) &
        (ctrl_df['af_max'] >= c['af_max'] - AF_TOL) & (ctrl_df['af_max'] <= c['af_max'] + AF_TOL) &
        (ctrl_df['v5_score'] <= c['v5_score'] - gap) &
        (~ctrl_df.index.isin(ctrl_used))
    )
    cands = ctrl_df[mask]
    if len(cands) == 0: continue
    cands = cands.copy()
    cands['dist'] = (np.abs(cands['gc'] - c['gc'])/GC_TOL +
                     np.abs(cands['af_max'] - c['af_max'])/AF_TOL)
    pick = cands.sort_values('dist').iloc[0]
    selected_cases.append(c.to_dict())
    selected_ctrls.append(pick.drop('dist').to_dict())
    ctrl_used.add(pick.name)

print(f"  matched pairs: {len(selected_cases)}")
if len(selected_cases) < 20:
    print(f"  ⚠️ too few — relax GC_TOL/AF_TOL or accept smaller n")
    sys.exit(1)

# Save
case_out = pd.DataFrame(selected_cases); case_out.insert(0, 'group', 'CASE')
ctrl_out = pd.DataFrame(selected_ctrls); ctrl_out.insert(0, 'group', 'CONTROL')
cols = ['group','rs_id','chrom','pos','ref','alt','v5_score','gc','af_max','af_std',
        'in_sp1_motif','dna_ref','dna_alt','dna_ref_rc','dna_alt_rc']
case_out[cols].to_csv(f"{OUT_DIR}/chr10_Wp_L3_case_variants.tsv", sep='\t', index=False)
ctrl_out[cols].to_csv(f"{OUT_DIR}/chr10_Wp_L3_control_variants.tsv", sep='\t', index=False)

# Sanity report
print(f"\n  case W_p_L3 mean: {case_out['v5_score'].mean():.3f}")
print(f"  ctrl W_p_L3 mean: {ctrl_out['v5_score'].mean():.3f}")
print(f"  case GC mean: {case_out['gc'].mean():.3f}; ctrl: {ctrl_out['gc'].mean():.3f}")
print(f"  overlap with old set: {sum(1 for c in selected_cases if c['rs_id'] in old_rsids)}/30 (should be 0)")

# Sanity: also compute hidden_norm[L11] at these positions to check independence
hn_L11 = atlas['signal'][0, 3, :].astype(np.float32)  # hidden_norm[L11]
hn_at_case = [hn_L11[max(0,int(p)-101):int(p)+99].mean() for p in case_out['pos']]
hn_at_ctrl = [hn_L11[max(0,int(p)-101):int(p)+99].mean() for p in ctrl_out['pos']]
from scipy import stats
u, p = stats.mannwhitneyu(hn_at_case, hn_at_ctrl, alternative='two-sided')
print(f"\n  Sanity: hidden_norm[L11] at W_p[L3] cases vs ctrls:")
print(f"    case mean={np.mean(hn_at_case):.2f}, ctrl mean={np.mean(hn_at_ctrl):.2f}, p={p:.3e}")
print(f"    -> if p > 0.05, this confirms W_p[L3] selection is INDEPENDENT of hidden_norm[L11]")

print(f"\n[✓] W_p[L3] independent case-control set saved.")
print(f"    Next: run sp1_boltz_runner.py adapted to this set.")
