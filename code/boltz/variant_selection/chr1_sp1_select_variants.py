#!/usr/bin/env python3
"""
chr1 SP1 Case-Control Selector — Pre-Registered Replication
============================================================
Mirror of the chr10 protocol that produced the 30+30 SP1 case/control set
that yielded d=-0.77, p_bonf=0.013 in v3.

Pre-registered hypothesis (frozen 2026-05-09 BEFORE any chr1 Boltz run):
    H8: SP1 case<control on chr1 will replicate the chr10 SP1 result.

Decision rule (frozen, written before script run):
    chr1 SP1 d <= -0.4 AND p_one <= 0.05  -> STRONG REPLICATION (write to paper)
    chr1 SP1 d <= -0.2 AND p_one <= 0.20  -> WEAK REPLICATION (supplementary note)
    chr1 SP1 d >  -0.2 OR reverse direction -> NULL (exclude from paper, document)

Variant selection protocol (identical to chr10):
    - V5 W_p chr1 atlas top-1% bins (200-bp resolution) for cases
    - GC-matched (±0.02), AF-matched (±0.005) controls excluded from V5 top-5%
    - Allele frequency >= 1%, both alleles
    - Min V5 score gap of 7 (cases > controls)
    - All variants must be biallelic SNVs with PASS filter

Output: chr1_case_variants.tsv, chr1_control_variants.tsv (same schema as chr10)
"""

import os, sys, gzip, time
import numpy as np
import pandas as pd
import pysam

# ============================================================
# PRE-REGISTRATION HASH
# ============================================================
PRE_REG_HASH = "2026-05-09:chr1_SP1_replication:N=30+30:V5top1%_vs_matched"
print(f"[PRE-REG] {PRE_REG_HASH}")

# ============================================================
# CONFIG
# ============================================================
ATLAS_CHR1   = "/root/autodl-tmp/exp3_zenodo/atlases/V5_LARGE_12L_ALL_SIGNALS_chr1_layers0_3_6_11.npz"
FASTA_CHR1   = "/root/autodl-fs/FDM-v2/data/hg38_v2/chr1.fa.gz"
GNOMAD_CHR1  = "/root/autodl-fs/gnomad/gnomad_v3.1.2_chr1.vcf.bgz"
OUT_DIR      = "/root/autodl-tmp/boltz_rerun/chr1_replication"
N_CASES      = 30
N_CONTROLS   = 30
BIN_SIZE     = 200
DNA_FLANK    = 20  # 41 bp window = ALT pos +/- 20
MIN_AF       = 0.01
GC_TOL       = 0.02
AF_TOL       = 0.005
MIN_V5_GAP   = 7.0
SEED         = 42
RNG          = np.random.default_rng(SEED)

os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================
# 1. SANITY CHECK ON gnomAD VCF
# ============================================================
print(f"[1/5] Verifying gnomAD chr1 VCF integrity ...")
fsize = os.path.getsize(GNOMAD_CHR1)
print(f"  file size: {fsize/1e9:.2f} GB")
if fsize < 5e9:
    print(f"  ❌ FAILED: chr1 gnomAD VCF is {fsize/1e9:.2f} GB but should be ~50 GB.")
    print(f"  ❌ The file appears INCOMPLETE — likely a partial download.")
    print(f"  ❌ Re-download from https://gnomad.broadinstitute.org/downloads")
    print(f"     before running this script.")
    print(f"     Alternatively, fall back to chr22 SP1 replication (chr22 VCF should be ~5 GB).")
    sys.exit(1)

# Try opening with pysam and counting records in a small region
try:
    vcf = pysam.VariantFile(GNOMAD_CHR1)
    test_region = list(vcf.fetch("chr1", 1_000_000, 1_010_000))
    print(f"  ✅ VCF open OK; {len(test_region)} variants in first test region.")
except Exception as e:
    print(f"  ❌ FAILED: cannot open VCF: {e}")
    sys.exit(1)

# ============================================================
# 2. LOAD chr1 V5 atlas + identify top-1% / top-5% / non-top-5% bins
# ============================================================
print(f"[2/5] Loading chr1 V5 atlas ...")
atlas = np.load(ATLAS_CHR1)
signal = atlas['signal']
target_layers = list(atlas['target_layers'])
signal_names  = list(atlas['signal_names'])

L11_IDX = target_layers.index(11)
WP_IDX  = signal_names.index('W_p')
W_p_chr1 = signal[L11_IDX, WP_IDX, :].astype(np.float32)
chr1_len = len(W_p_chr1)
print(f"  chr1 length: {chr1_len:,} bp")

# Bin into 200-bp non-overlapping bins and rank
n_bins = chr1_len // BIN_SIZE
W_p_bins = W_p_chr1[:n_bins * BIN_SIZE].reshape(n_bins, BIN_SIZE).mean(axis=1)
print(f"  n_bins (200 bp): {n_bins:,}; W_p mean={W_p_bins.mean():.4f}")

# Exclude telomeric/centromeric: drop first/last 10 Mb and chr1 centromere ~120-145 Mb
def safe_bin(b):
    pos = b * BIN_SIZE
    if pos < 10_000_000: return False
    if pos > chr1_len - 10_000_000: return False
    if 120_000_000 < pos < 145_000_000: return False  # centromere
    return True

# Top 1% and Top 5% thresholds
top_1pc = np.percentile(W_p_bins, 99.0)
top_5pc = np.percentile(W_p_bins, 95.0)
print(f"  V5 top-1% threshold: {top_1pc:.3f}")
print(f"  V5 top-5% threshold: {top_5pc:.3f}")

case_bin_pool = [b for b in range(n_bins) if W_p_bins[b] >= top_1pc and safe_bin(b)]
ctrl_bin_pool = [b for b in range(n_bins) if W_p_bins[b] <  top_5pc and safe_bin(b)]
print(f"  case-eligible bins: {len(case_bin_pool):,}")
print(f"  control-eligible bins: {len(ctrl_bin_pool):,}")

# ============================================================
# 3. SCAN VCF + EXTRACT VARIANTS WITH AF >= 1% IN CASE BINS
# ============================================================
print(f"[3/5] Scanning gnomAD VCF for case bin variants ...")
fa = pysam.FastaFile(FASTA_CHR1)

def extract_dna_window(chrom, pos, ref, alt):
    """Returns (dna_ref, dna_alt, dna_ref_rc, dna_alt_rc)."""
    s = pos - 1 - DNA_FLANK
    e = pos - 1 + DNA_FLANK + 1
    seq = fa.fetch(chrom, s, e).upper()
    if len(seq) != 2 * DNA_FLANK + 1:
        return None
    dna_ref = seq
    rel = DNA_FLANK
    if seq[rel] != ref:
        # ref mismatch — skip
        return None
    dna_alt = seq[:rel] + alt + seq[rel+1:]
    rc_table = str.maketrans('ACGTN', 'TGCAN')
    dna_ref_rc = dna_ref.translate(rc_table)[::-1]
    dna_alt_rc = dna_alt.translate(rc_table)[::-1]
    return dna_ref, dna_alt, dna_ref_rc, dna_alt_rc

def gc_of_seq(seq):
    if len(seq) == 0: return 0.0
    return (seq.count('G') + seq.count('C')) / len(seq)

# SP1 motif (JASPAR MA0079) approximate: GGGCGGGGC pattern
SP1_MOTIF = ['GGGCGG', 'CCGCCC', 'GGGGCG', 'CGCCCC']  # canonical and rc variants

def in_sp1_motif(seq):
    return any(m in seq for m in SP1_MOTIF)

def get_af_max(rec):
    """Extract max AF across populations from gnomAD INFO."""
    afs = []
    for k in ['AF', 'AF_afr', 'AF_amr', 'AF_eas', 'AF_nfe', 'AF_sas']:
        v = rec.info.get(k, None)
        if v is None: continue
        if isinstance(v, tuple):
            afs.extend([float(x) for x in v if x is not None])
        else:
            afs.append(float(v))
    return max(afs) if afs else 0.0

def get_af_std(rec):
    afs = []
    for k in ['AF_afr', 'AF_amr', 'AF_eas', 'AF_nfe', 'AF_sas']:
        v = rec.info.get(k, None)
        if v is None: continue
        if isinstance(v, tuple) and len(v) == 1:
            afs.append(float(v[0]))
        elif not isinstance(v, tuple):
            afs.append(float(v))
    return float(np.std(afs)) if len(afs) >= 3 else 0.0

case_pool, ctrl_pool = [], []

# Helper: which bin a position belongs to
def bin_of(pos):
    return (pos - 1) // BIN_SIZE

# Walk VCF efficiently — for each bin in case_bin_pool, fetch its 200 bp
print(f"  collecting variants from {len(case_bin_pool):,} case bins (this may take ~3 min) ...")
t0 = time.time()
for i, b in enumerate(case_bin_pool):
    s = b * BIN_SIZE
    e = (b + 1) * BIN_SIZE
    try:
        for rec in vcf.fetch("chr1", s, e):
            if rec.filter.keys() and 'PASS' not in rec.filter.keys():
                continue
            if rec.alts is None or len(rec.alts) != 1: continue
            ref, alt = rec.ref, rec.alts[0]
            if len(ref) != 1 or len(alt) != 1: continue
            af = get_af_max(rec)
            if af < MIN_AF: continue
            af_std = get_af_std(rec)
            dna = extract_dna_window("chr1", rec.pos, ref, alt)
            if dna is None: continue
            dna_ref, dna_alt, dna_ref_rc, dna_alt_rc = dna
            v5 = float(W_p_bins[b])
            gc = gc_of_seq(dna_ref)
            case_pool.append({
                'rs_id': rec.id or f"chr1_{rec.pos}_{ref}_{alt}",
                'chrom': 'chr1', 'pos': rec.pos, 'ref': ref, 'alt': alt,
                'v5_score': v5, 'gc': gc, 'af_max': af, 'af_std': af_std,
                'in_sp1_motif': in_sp1_motif(dna_ref) or in_sp1_motif(dna_ref_rc),
                'dna_ref': dna_ref, 'dna_alt': dna_alt,
                'dna_ref_rc': dna_ref_rc, 'dna_alt_rc': dna_alt_rc,
            })
    except (ValueError, KeyError) as e:
        continue
    if (i+1) % 500 == 0:
        print(f"    case bin scan {i+1}/{len(case_bin_pool)} — {len(case_pool)} candidates, {time.time()-t0:.0f}s")

print(f"  case candidates: {len(case_pool)}")

print(f"  collecting variants from random {len(ctrl_bin_pool):,} control bins ...")
ctrl_bin_sample = RNG.choice(ctrl_bin_pool, size=min(50_000, len(ctrl_bin_pool)), replace=False)
t0 = time.time()
for i, b in enumerate(ctrl_bin_sample):
    s = b * BIN_SIZE
    e = (b + 1) * BIN_SIZE
    try:
        for rec in vcf.fetch("chr1", s, e):
            if rec.filter.keys() and 'PASS' not in rec.filter.keys():
                continue
            if rec.alts is None or len(rec.alts) != 1: continue
            ref, alt = rec.ref, rec.alts[0]
            if len(ref) != 1 or len(alt) != 1: continue
            af = get_af_max(rec)
            if af < MIN_AF: continue
            af_std = get_af_std(rec)
            dna = extract_dna_window("chr1", rec.pos, ref, alt)
            if dna is None: continue
            dna_ref, dna_alt, dna_ref_rc, dna_alt_rc = dna
            v5 = float(W_p_bins[b])
            gc = gc_of_seq(dna_ref)
            ctrl_pool.append({
                'rs_id': rec.id or f"chr1_{rec.pos}_{ref}_{alt}",
                'chrom': 'chr1', 'pos': rec.pos, 'ref': ref, 'alt': alt,
                'v5_score': v5, 'gc': gc, 'af_max': af, 'af_std': af_std,
                'in_sp1_motif': in_sp1_motif(dna_ref) or in_sp1_motif(dna_ref_rc),
                'dna_ref': dna_ref, 'dna_alt': dna_alt,
                'dna_ref_rc': dna_ref_rc, 'dna_alt_rc': dna_alt_rc,
            })
    except (ValueError, KeyError):
        continue
    if (i+1) % 5000 == 0:
        print(f"    ctrl bin scan {i+1}/{len(ctrl_bin_sample)} — {len(ctrl_pool)} candidates, {time.time()-t0:.0f}s")

print(f"  control candidates: {len(ctrl_pool)}")

# ============================================================
# 4. MATCHING: for each case, find a GC/AF-matched control with V5 gap >= MIN_V5_GAP
# ============================================================
print(f"[4/5] Matching cases to controls ...")
case_df = pd.DataFrame(case_pool)
ctrl_df = pd.DataFrame(ctrl_pool)

# Sort cases by descending V5 to pick the strongest
case_df = case_df.sort_values('v5_score', ascending=False).reset_index(drop=True)

selected_cases, selected_ctrls = [], []
ctrl_used = set()

for _, c in case_df.iterrows():
    if len(selected_cases) >= N_CASES: break
    # Find compatible controls
    mask = (
        (ctrl_df['gc'] >= c['gc'] - GC_TOL) & (ctrl_df['gc'] <= c['gc'] + GC_TOL) &
        (ctrl_df['af_max'] >= c['af_max'] - AF_TOL) & (ctrl_df['af_max'] <= c['af_max'] + AF_TOL) &
        (ctrl_df['v5_score'] <= c['v5_score'] - MIN_V5_GAP) &
        (~ctrl_df.index.isin(ctrl_used))
    )
    candidates = ctrl_df[mask]
    if len(candidates) == 0:
        continue
    # Pick the one with closest GC*AF distance
    candidates = candidates.copy()
    candidates['dist'] = (
        np.abs(candidates['gc'] - c['gc']) / GC_TOL +
        np.abs(candidates['af_max'] - c['af_max']) / AF_TOL
    )
    pick = candidates.sort_values('dist').iloc[0]
    selected_cases.append(c.to_dict())
    selected_ctrls.append(pick.drop('dist').to_dict())
    ctrl_used.add(pick.name)

print(f"  matched pairs: {len(selected_cases)}")

if len(selected_cases) < N_CASES:
    print(f"  ⚠️ WARNING: only {len(selected_cases)} pairs matched (target {N_CASES})")
    print(f"     Consider relaxing GC_TOL, AF_TOL, or MIN_V5_GAP")
    if len(selected_cases) < 20:
        print(f"  ❌ Too few pairs — chr1 SP1 replication infeasible.")
        sys.exit(1)

# ============================================================
# 5. SAVE TSVs (same schema as chr10)
# ============================================================
print(f"[5/5] Saving TSVs to {OUT_DIR}/ ...")
case_out = pd.DataFrame(selected_cases)
case_out.insert(0, 'group', 'CASE')
ctrl_out = pd.DataFrame(selected_ctrls)
ctrl_out.insert(0, 'group', 'CONTROL')

cols = ['group', 'rs_id', 'chrom', 'pos', 'ref', 'alt',
        'v5_score', 'gc', 'af_max', 'af_std', 'in_sp1_motif',
        'dna_ref', 'dna_alt', 'dna_ref_rc', 'dna_alt_rc']
case_out[cols].to_csv(f"{OUT_DIR}/chr1_case_variants.tsv", sep='\t', index=False)
ctrl_out[cols].to_csv(f"{OUT_DIR}/chr1_control_variants.tsv", sep='\t', index=False)

# Sanity table
print(f"\n  case V5 mean: {case_out['v5_score'].mean():.2f} (range {case_out['v5_score'].min():.2f}-{case_out['v5_score'].max():.2f})")
print(f"  ctrl V5 mean: {ctrl_out['v5_score'].mean():.2f} (range {ctrl_out['v5_score'].min():.2f}-{ctrl_out['v5_score'].max():.2f})")
print(f"  case GC mean: {case_out['gc'].mean():.3f}; ctrl GC mean: {ctrl_out['gc'].mean():.3f}")
print(f"  case AF mean: {case_out['af_max'].mean():.4f}; ctrl AF mean: {ctrl_out['af_max'].mean():.4f}")
print(f"  case in_sp1_motif: {case_out['in_sp1_motif'].sum()}/{len(case_out)}")

print(f"\n[✅] Variant selection complete.")
print(f"    Next step: run the existing SP1 Boltz runner on these variants:")
print(f"      python /root/autodl-tmp/boltz_rerun/scripts_rebuttal/sp1_runner_chr1.py")
