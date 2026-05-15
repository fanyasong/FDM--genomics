#!/usr/bin/env python3
"""
chr22 SP1 Case-Control Selector — Pre-Registered Replication (fallback)
=========================================================================
Used when chr1 gnomAD VCF is incomplete. chr22 V5 atlas + chr22 gnomAD
are both available. Note that chr22 was a *training* chromosome for V5-Large,
so a successful replication is somewhat weaker evidence than chr1 (untrained).

We pre-declare this asymmetry: chr22 success is suggestive but does not
prove out-of-distribution generalization; chr22 failure is informative.

Pre-registered decision rule (frozen 2026-05-09):
    chr22 SP1 d <= -0.4 AND p_one <= 0.05  -> SUGGESTIVE REPLICATION (supp note)
    chr22 SP1 d <= -0.2 AND p_one <= 0.20  -> WEAK SUGGESTIVE (supp note)
    chr22 SP1 d >  -0.2 OR reverse direction -> NULL (exclude, document)

Note: chr22 cannot be used for "STRONG REPLICATION" claim because it is
in V5-Large training set; this is a within-distribution sanity test only.
"""

import os, sys, time
import numpy as np
import pandas as pd
import pysam

PRE_REG_HASH = "2026-05-09:chr22_SP1_replication_fallback:N=30+30:V5top1%_vs_matched"
print(f"[PRE-REG] {PRE_REG_HASH}")
print(f"[NOTE]    chr22 was in V5 training set — this is in-distribution sanity")

# ============================================================
# CONFIG
# ============================================================
ATLAS_CHR22  = "/root/autodl-tmp/exp3_zenodo/atlases/V5_LARGE_12L_ALL_SIGNALS_chr22_layers0_3_6_11.npz"
FASTA_GZ     = "/root/autodl-fs/FDM-v2/data/hg38_v2/chr22.fa.gz"
FASTA_OUT    = "/root/autodl-tmp/fasta/chr22.fa"
GNOMAD_CHR22 = "/root/autodl-fs/gnomad/gnomad_v3.1.2_chr22.vcf.bgz"
OUT_DIR      = "/root/autodl-tmp/boltz_rerun/chr22_replication"
N_CASES      = 30
N_CONTROLS   = 30
BIN_SIZE     = 200
DNA_FLANK    = 20
MIN_AF       = 0.01
GC_TOL       = 0.02
AF_TOL       = 0.005
MIN_V5_GAP   = 7.0
SEED         = 42
RNG          = np.random.default_rng(SEED)

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(os.path.dirname(FASTA_OUT), exist_ok=True)

# ============================================================
# 0. UNGZIP FASTA IF NEEDED
# ============================================================
if not os.path.exists(FASTA_OUT):
    print(f"[0] Decompressing chr22 fasta ...")
    import gzip, shutil
    with gzip.open(FASTA_GZ, 'rb') as fin, open(FASTA_OUT, 'wb') as fout:
        shutil.copyfileobj(fin, fout)
    print(f"  wrote {os.path.getsize(FASTA_OUT)/1e6:.0f} MB")

# ============================================================
# 1. SANITY CHECK gnomAD VCF
# ============================================================
print(f"[1/5] Verifying gnomAD chr22 VCF ...")
fsize = os.path.getsize(GNOMAD_CHR22)
print(f"  file size: {fsize/1e9:.2f} GB")
if fsize < 5e9:
    print(f"  ❌ chr22 VCF only {fsize/1e9:.2f} GB; expected ~15 GB.")
    sys.exit(1)

vcf = pysam.VariantFile(GNOMAD_CHR22)
test_region = list(vcf.fetch("chr22", 16_000_000, 16_010_000))
print(f"  ✅ VCF open OK; {len(test_region)} variants in test region.")

# ============================================================
# 2. LOAD chr22 V5 atlas
# ============================================================
print(f"[2/5] Loading chr22 V5 atlas ...")
atlas = np.load(ATLAS_CHR22)
target_layers = list(atlas['target_layers'])
signal_names  = list(atlas['signal_names'])
L11_IDX = target_layers.index(11)
WP_IDX  = signal_names.index('W_p')
W_p = atlas['signal'][L11_IDX, WP_IDX, :].astype(np.float32)
chrom_len = len(W_p)
print(f"  chr22 length: {chrom_len:,} bp")

# Bin to 200 bp
n_bins = chrom_len // BIN_SIZE
W_p_bins = W_p[:n_bins * BIN_SIZE].reshape(n_bins, BIN_SIZE).mean(axis=1)
print(f"  n_bins: {n_bins:,}")

# chr22 has acrocentric short arm — only use q-arm (after position ~13 Mb)
# and exclude last 1 Mb (telomere)
def safe_bin(b):
    pos = b * BIN_SIZE
    if pos < 13_000_000: return False
    if pos > chrom_len - 1_000_000: return False
    return True

top_1pc = np.percentile(W_p_bins[[safe_bin(b) for b in range(n_bins)]], 99.0)
top_5pc = np.percentile(W_p_bins[[safe_bin(b) for b in range(n_bins)]], 95.0)
print(f"  top-1% threshold: {top_1pc:.3f}; top-5%: {top_5pc:.3f}")

case_bin_pool = [b for b in range(n_bins) if W_p_bins[b] >= top_1pc and safe_bin(b)]
ctrl_bin_pool = [b for b in range(n_bins) if W_p_bins[b] <  top_5pc and safe_bin(b)]
print(f"  case-eligible: {len(case_bin_pool):,}, control-eligible: {len(ctrl_bin_pool):,}")

# ============================================================
# 3. SCAN VCF
# ============================================================
print(f"[3/5] Scanning gnomAD VCF ...")
fa = pysam.FastaFile(FASTA_OUT)

def gc_of(s):
    return (s.count('G') + s.count('C')) / max(len(s), 1)

def get_af_max(rec):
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
        if isinstance(v, tuple) and len(v) >= 1:
            afs.append(float(v[0]))
        elif not isinstance(v, tuple):
            afs.append(float(v))
    return float(np.std(afs)) if len(afs) >= 3 else 0.0

def extract_dna_window(chrom, pos, ref, alt):
    s = pos - 1 - DNA_FLANK
    e = pos - 1 + DNA_FLANK + 1
    seq = fa.fetch(chrom, s, e).upper()
    if len(seq) != 2 * DNA_FLANK + 1: return None
    if seq[DNA_FLANK] != ref: return None
    dna_alt = seq[:DNA_FLANK] + alt + seq[DNA_FLANK+1:]
    rc_table = str.maketrans('ACGTN', 'TGCAN')
    return seq, dna_alt, seq.translate(rc_table)[::-1], dna_alt.translate(rc_table)[::-1]

SP1_MOTIF = ['GGGCGG', 'CCGCCC', 'GGGGCG', 'CGCCCC']
def in_sp1(s): return any(m in s for m in SP1_MOTIF)

case_pool, ctrl_pool = [], []

t0 = time.time()
for i, b in enumerate(case_bin_pool):
    s = b * BIN_SIZE
    e = (b + 1) * BIN_SIZE
    try:
        for rec in vcf.fetch("chr22", s, e):
            if rec.filter.keys() and 'PASS' not in rec.filter.keys(): continue
            if rec.alts is None or len(rec.alts) != 1: continue
            ref, alt = rec.ref, rec.alts[0]
            if len(ref) != 1 or len(alt) != 1: continue
            af = get_af_max(rec)
            if af < MIN_AF: continue
            dna = extract_dna_window("chr22", rec.pos, ref, alt)
            if dna is None: continue
            dr, da, drrc, darc = dna
            v5 = float(W_p_bins[b])
            case_pool.append({
                'rs_id': rec.id or f"chr22_{rec.pos}_{ref}_{alt}",
                'chrom': 'chr22', 'pos': rec.pos, 'ref': ref, 'alt': alt,
                'v5_score': v5, 'gc': gc_of(dr), 'af_max': af, 'af_std': get_af_std(rec),
                'in_sp1_motif': in_sp1(dr) or in_sp1(drrc),
                'dna_ref': dr, 'dna_alt': da,
                'dna_ref_rc': drrc, 'dna_alt_rc': darc,
            })
    except (ValueError, KeyError):
        continue
    if (i+1) % 500 == 0:
        print(f"    case bin {i+1}/{len(case_bin_pool)} — {len(case_pool)} candidates, {time.time()-t0:.0f}s")
print(f"  case candidates: {len(case_pool)}")

ctrl_sample = RNG.choice(ctrl_bin_pool, size=min(20_000, len(ctrl_bin_pool)), replace=False)
t0 = time.time()
for i, b in enumerate(ctrl_sample):
    s = b * BIN_SIZE
    e = (b + 1) * BIN_SIZE
    try:
        for rec in vcf.fetch("chr22", s, e):
            if rec.filter.keys() and 'PASS' not in rec.filter.keys(): continue
            if rec.alts is None or len(rec.alts) != 1: continue
            ref, alt = rec.ref, rec.alts[0]
            if len(ref) != 1 or len(alt) != 1: continue
            af = get_af_max(rec)
            if af < MIN_AF: continue
            dna = extract_dna_window("chr22", rec.pos, ref, alt)
            if dna is None: continue
            dr, da, drrc, darc = dna
            v5 = float(W_p_bins[b])
            ctrl_pool.append({
                'rs_id': rec.id or f"chr22_{rec.pos}_{ref}_{alt}",
                'chrom': 'chr22', 'pos': rec.pos, 'ref': ref, 'alt': alt,
                'v5_score': v5, 'gc': gc_of(dr), 'af_max': af, 'af_std': get_af_std(rec),
                'in_sp1_motif': in_sp1(dr) or in_sp1(drrc),
                'dna_ref': dr, 'dna_alt': da,
                'dna_ref_rc': drrc, 'dna_alt_rc': darc,
            })
    except (ValueError, KeyError):
        continue
    if (i+1) % 2000 == 0:
        print(f"    ctrl bin {i+1}/{len(ctrl_sample)} — {len(ctrl_pool)} candidates, {time.time()-t0:.0f}s")
print(f"  control candidates: {len(ctrl_pool)}")

# ============================================================
# 4. MATCHING
# ============================================================
print(f"[4/5] Matching cases to controls ...")
case_df = pd.DataFrame(case_pool).sort_values('v5_score', ascending=False).reset_index(drop=True)
ctrl_df = pd.DataFrame(ctrl_pool).reset_index(drop=True)

selected_cases, selected_ctrls = [], []
ctrl_used = set()
for _, c in case_df.iterrows():
    if len(selected_cases) >= N_CASES: break
    mask = (
        (ctrl_df['gc'] >= c['gc'] - GC_TOL) & (ctrl_df['gc'] <= c['gc'] + GC_TOL) &
        (ctrl_df['af_max'] >= c['af_max'] - AF_TOL) & (ctrl_df['af_max'] <= c['af_max'] + AF_TOL) &
        (ctrl_df['v5_score'] <= c['v5_score'] - MIN_V5_GAP) &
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
    print(f"  ⚠️ Only {len(selected_cases)} pairs — too few. Relax GC_TOL or MIN_V5_GAP.")
    sys.exit(1)

# ============================================================
# 5. SAVE
# ============================================================
print(f"[5/5] Saving ...")
case_out = pd.DataFrame(selected_cases); case_out.insert(0, 'group', 'CASE')
ctrl_out = pd.DataFrame(selected_ctrls); ctrl_out.insert(0, 'group', 'CONTROL')
cols = ['group', 'rs_id', 'chrom', 'pos', 'ref', 'alt',
        'v5_score', 'gc', 'af_max', 'af_std', 'in_sp1_motif',
        'dna_ref', 'dna_alt', 'dna_ref_rc', 'dna_alt_rc']
case_out[cols].to_csv(f"{OUT_DIR}/chr22_case_variants.tsv", sep='\t', index=False)
ctrl_out[cols].to_csv(f"{OUT_DIR}/chr22_control_variants.tsv", sep='\t', index=False)

print(f"\n  case V5 mean: {case_out['v5_score'].mean():.2f} (range {case_out['v5_score'].min():.2f}-{case_out['v5_score'].max():.2f})")
print(f"  ctrl V5 mean: {ctrl_out['v5_score'].mean():.2f} (range {ctrl_out['v5_score'].min():.2f}-{ctrl_out['v5_score'].max():.2f})")
print(f"  case GC mean: {case_out['gc'].mean():.3f}; ctrl GC mean: {ctrl_out['gc'].mean():.3f}")
print(f"  case AF mean: {case_out['af_max'].mean():.4f}; ctrl AF mean: {ctrl_out['af_max'].mean():.4f}")
print(f"\n[✅] chr22 variant selection complete.")
print(f"    Next: run chr22_sp1_boltz_runner.py (same as chr1 but with chr22 paths)")
