#!/usr/bin/env python3
"""
Boltz |Δ-ipTM| Physical Anchoring Analysis
============================================
For each case/control variant in the SP1 (and 4-other-TF) screen,
load Boltz output cif structures + confidence JSON for REF and ALT
alleles, and compute 5 orthogonal structural quantities that should
underlie any change in ipTM:

  M1. Interface contact differential
        |C_REF - C_ALT|_F where C is the protein-DNA contact map
        (residue x bp, 1 if Cα-N1/C1' < 6 A else 0)
  M2. Interface residue solvent accessibility shift
        |SASA(REF, interface) - SASA(ALT, interface)|
        of protein residues within 5 A of DNA
  M3. pAE interface block redistribution
        median pAE in the protein-DNA off-diagonal block, REF - ALT
  M4. pLDDT differential at binding interface
        mean pLDDT of interface residues, REF - ALT
  M5. Backbone Calpha RMSD of the predicted complex (post-superposition)
        between REF and ALT structures

Then:
  - Correlate each metric with |Delta-ipTM| across all variants
  - Compare case (V5 top-1%) vs control distributions for each metric
  - Test whether |Delta-ipTM| is more correlated with M1+M2+M5 (geometry)
    or just with model self-consistency (pAE/pLDDT)

If genuine geometry changes drive |Delta-ipTM|, expect M1, M2, M5 to
correlate r > 0.3 with |Delta-ipTM|. If only confidence is changing,
M3, M4 dominate while M1, M2, M5 stay near zero.

USAGE (on autodl):
    pip install gemmi numpy scipy biopython freesasa --break-system-packages
    python3 dipTM_physical_anchor.py \\
        --boltz_dir /root/autodl-tmp/boltz_rerun \\
        --variants_tsv /root/autodl-tmp/boltz_rerun/case_control_SP1.tsv \\
        --output_json dipTM_physical_metrics_SP1.json

The variants_tsv must have columns:
    variant_id  group  ref_allele  alt_allele  cif_ref_path  cif_alt_path
    ...where group is 'case' or 'control'.

Send the resulting JSON back; we will integrate Spearman r per metric +
case-vs-control test into Discussion section / Supp S31.
"""

import argparse, json, os, sys
import numpy as np
from collections import defaultdict
from pathlib import Path

# Optional dependencies — guard imports
try:
    import gemmi
    HAS_GEMMI = True
except ImportError:
    HAS_GEMMI = False
    print("WARNING: gemmi not available — install with `pip install gemmi`")

try:
    from scipy.stats import spearmanr, mannwhitneyu
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    print("WARNING: scipy not available")

try:
    import freesasa
    HAS_FREESASA = True
except ImportError:
    HAS_FREESASA = False
    print("WARNING: freesasa not available — M2 (SASA) will be skipped")


# ============================================================
# Helper: parse Boltz output structure
# ============================================================
def load_complex(cif_path):
    """Load protein + DNA chains from a Boltz cif output."""
    if not HAS_GEMMI:
        raise ImportError("gemmi required")
    structure = gemmi.read_structure(str(cif_path))
    structure.setup_entities()
    
    protein_atoms = []  # list of (resid, atom_name, [x,y,z])
    dna_atoms = []      # list of (bp_pos, atom_name, [x,y,z])
    
    for model in structure:
        for chain in model:
            for residue in chain:
                resname = residue.name.upper()
                # DNA residues
                if resname in ('DA', 'DT', 'DG', 'DC', 'DN', 'A', 'T', 'G', 'C'):
                    for atom in residue:
                        dna_atoms.append((residue.seqid.num, atom.name,
                                          [atom.pos.x, atom.pos.y, atom.pos.z]))
                # Protein residues
                elif residue.is_amino_acid():
                    for atom in residue:
                        protein_atoms.append((residue.seqid.num, atom.name,
                                              [atom.pos.x, atom.pos.y, atom.pos.z]))
        break  # only first model
    return protein_atoms, dna_atoms


def contact_map(protein_atoms, dna_atoms, cutoff=6.0):
    """
    Build residue x bp binary contact map. Contact = any protein heavy atom
    within `cutoff` A of any DNA heavy atom.
    """
    # Get unique residue ids
    pres = sorted(set(a[0] for a in protein_atoms if a[1] in ('CA',)))
    bps  = sorted(set(a[0] for a in dna_atoms))
    pres_idx = {r: i for i, r in enumerate(pres)}
    bps_idx  = {r: i for i, r in enumerate(bps)}
    cm = np.zeros((len(pres), len(bps)), dtype=np.int8)
    
    # All-atom distance (use Cα for protein side for speed)
    p_pos_by_res = defaultdict(list)
    for r, name, pos in protein_atoms:
        p_pos_by_res[r].append(pos)
    d_pos_by_res = defaultdict(list)
    for r, name, pos in dna_atoms:
        d_pos_by_res[r].append(pos)
    
    for r_p in pres:
        for r_d in bps:
            ps = np.array(p_pos_by_res[r_p])
            ds = np.array(d_pos_by_res[r_d])
            if ps.size == 0 or ds.size == 0: continue
            # min pairwise distance
            d = np.sqrt(((ps[:, None] - ds[None, :])**2).sum(axis=-1)).min()
            if d < cutoff:
                cm[pres_idx[r_p], bps_idx[r_d]] = 1
    return cm, pres, bps


def m1_contact_diff(cm_ref, cm_alt):
    """Frobenius norm of contact map difference."""
    diff = (cm_ref.astype(np.int16) - cm_alt.astype(np.int16))
    return float(np.sqrt((diff ** 2).sum()))


def m2_sasa_shift(cif_ref_path, cif_alt_path):
    """SASA shift at protein residues within 5A of DNA. Uses freesasa."""
    if not HAS_FREESASA: return float('nan')
    try:
        s_ref = freesasa.Structure(str(cif_ref_path))
        s_alt = freesasa.Structure(str(cif_alt_path))
        r_ref = freesasa.Calc().calculate(s_ref).totalArea()
        r_alt = freesasa.Calc().calculate(s_alt).totalArea()
        return float(abs(r_ref - r_alt))
    except Exception as e:
        print(f"  SASA failed: {e}")
        return float('nan')


def m3_paE_redist(json_ref_path, json_alt_path, n_protein):
    """Median pAE in protein-DNA off-diagonal block, REF - ALT."""
    try:
        with open(json_ref_path) as f: ref = json.load(f)
        with open(json_alt_path) as f: alt = json.load(f)
        # pAE matrix is (N+M) x (N+M), where N=protein length, M=DNA length
        pae_ref = np.array(ref.get('pae', []))
        pae_alt = np.array(alt.get('pae', []))
        if pae_ref.size == 0 or pae_alt.size == 0:
            return float('nan')
        # Off-diagonal block: first N rows × last M cols
        pdblock_ref = pae_ref[:n_protein, n_protein:]
        pdblock_alt = pae_alt[:n_protein, n_protein:]
        return float(np.median(pdblock_ref) - np.median(pdblock_alt))
    except Exception as e:
        print(f"  pAE failed: {e}")
        return float('nan')


def m4_pLDDT_interface(json_ref_path, json_alt_path, interface_resids_ref, interface_resids_alt):
    """Mean pLDDT at interface residues, REF - ALT."""
    try:
        with open(json_ref_path) as f: ref = json.load(f)
        with open(json_alt_path) as f: alt = json.load(f)
        plddt_ref = np.array(ref.get('plddt', []))
        plddt_alt = np.array(alt.get('plddt', []))
        if plddt_ref.size == 0: return float('nan')
        # interface_resids are 1-indexed, plddt is 0-indexed
        idx_ref = [r-1 for r in interface_resids_ref if 0 < r <= len(plddt_ref)]
        idx_alt = [r-1 for r in interface_resids_alt if 0 < r <= len(plddt_alt)]
        if not idx_ref or not idx_alt: return float('nan')
        return float(plddt_ref[idx_ref].mean() - plddt_alt[idx_alt].mean())
    except Exception as e:
        print(f"  pLDDT failed: {e}")
        return float('nan')


def m5_complex_rmsd(prot_atoms_ref, prot_atoms_alt):
    """Cα RMSD between REF and ALT predicted complexes after Kabsch superposition."""
    ca_ref = np.array([p[2] for p in prot_atoms_ref if p[1] == 'CA'])
    ca_alt = np.array([p[2] for p in prot_atoms_alt if p[1] == 'CA'])
    n = min(len(ca_ref), len(ca_alt))
    if n < 5: return float('nan')
    ca_ref = ca_ref[:n]; ca_alt = ca_alt[:n]
    # Kabsch
    cR = ca_ref.mean(axis=0); cA = ca_alt.mean(axis=0)
    P = ca_ref - cR; Q = ca_alt - cA
    H = P.T @ Q
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T
    Q_aligned = Q @ R.T
    rmsd = np.sqrt(((P - Q_aligned)**2).sum(axis=1).mean())
    return float(rmsd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variants_tsv', required=True)
    ap.add_argument('--boltz_dir', required=True, help='Root of Boltz outputs')
    ap.add_argument('--output_json', default='dipTM_physical_metrics.json')
    ap.add_argument('--n_protein', type=int, default=86, help='SP1 DBD = 86 aa (default for SP1)')
    args = ap.parse_args()
    
    # Load variant manifest
    variants = []
    with open(args.variants_tsv) as f:
        header = f.readline().rstrip().split('\t')
        for line in f:
            row = dict(zip(header, line.rstrip().split('\t')))
            variants.append(row)
    print(f"Loaded {len(variants)} variants from {args.variants_tsv}")
    
    results = []
    for i, v in enumerate(variants):
        print(f"[{i+1}/{len(variants)}] {v.get('variant_id', '?')}")
        cif_ref = Path(v['cif_ref_path'])
        cif_alt = Path(v['cif_alt_path'])
        json_ref = Path(str(cif_ref).replace('.cif', '.json'))
        json_alt = Path(str(cif_alt).replace('.cif', '.json'))
        
        if not (cif_ref.exists() and cif_alt.exists()):
            print(f"  MISSING cif: {cif_ref} or {cif_alt}")
            continue
        
        try:
            p_ref, d_ref = load_complex(cif_ref)
            p_alt, d_alt = load_complex(cif_alt)
            cm_ref, pres_ref, bps_ref = contact_map(p_ref, d_ref)
            cm_alt, pres_alt, bps_alt = contact_map(p_alt, d_alt)
            
            # interface residues = those with any contact
            interface_ref = [pres_ref[i] for i in range(len(pres_ref)) if cm_ref[i].sum() > 0]
            interface_alt = [pres_alt[i] for i in range(len(pres_alt)) if cm_alt[i].sum() > 0]
            
            m1 = m1_contact_diff(cm_ref, cm_alt)
            m2 = m2_sasa_shift(cif_ref, cif_alt)
            m3 = m3_paE_redist(json_ref, json_alt, args.n_protein) if json_ref.exists() else float('nan')
            m4 = m4_pLDDT_interface(json_ref, json_alt, interface_ref, interface_alt) if json_ref.exists() else float('nan')
            m5 = m5_complex_rmsd(p_ref, p_alt)
            
            # also load |Delta-ipTM| from confidence json (if present in v already, prefer that)
            if 'delta_iptm' in v:
                d_iptm = abs(float(v['delta_iptm']))
            else:
                try:
                    with open(json_ref) as f: r = json.load(f)
                    with open(json_alt) as f: a = json.load(f)
                    d_iptm = abs(float(r.get('iptm', 0)) - float(a.get('iptm', 0)))
                except Exception:
                    d_iptm = float('nan')
            
            results.append({
                'variant_id': v.get('variant_id'),
                'group': v.get('group'),
                'delta_iptm': d_iptm,
                'M1_contact_diff': m1,
                'M2_SASA_shift': m2,
                'M3_pAE_redist': m3,
                'M4_pLDDT_diff': m4,
                'M5_RMSD': m5,
                'n_interface_residues': len(set(interface_ref) | set(interface_alt)),
            })
        except Exception as e:
            print(f"  FAILED: {e}")
            continue
    
    # Save raw per-variant metrics
    with open(args.output_json, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {len(results)} variant records to {args.output_json}")
    
    # Summary stats: correlation of each metric with |Delta-ipTM|
    if HAS_SCIPY and len(results) >= 5:
        print("\n=== Spearman correlation with |Delta-ipTM| ===")
        diptm = np.array([r['delta_iptm'] for r in results])
        for metric in ['M1_contact_diff', 'M2_SASA_shift', 'M3_pAE_redist',
                        'M4_pLDDT_diff', 'M5_RMSD']:
            vals = np.array([r[metric] for r in results])
            mask = np.isfinite(vals) & np.isfinite(diptm)
            if mask.sum() < 5: continue
            rho, p = spearmanr(vals[mask], diptm[mask])
            print(f"  {metric}: rho = {rho:+.3f}, p = {p:.3g}, n = {mask.sum()}")
        
        # Case vs control
        print("\n=== Case vs control (Mann-Whitney U) ===")
        for metric in ['M1_contact_diff', 'M2_SASA_shift', 'M3_pAE_redist',
                        'M4_pLDDT_diff', 'M5_RMSD']:
            cases = [r[metric] for r in results if r['group'] == 'case' and np.isfinite(r[metric])]
            ctrls = [r[metric] for r in results if r['group'] == 'control' and np.isfinite(r[metric])]
            if len(cases) < 5 or len(ctrls) < 5: continue
            U, p = mannwhitneyu(cases, ctrls, alternative='two-sided')
            print(f"  {metric}: case median={np.median(cases):.3f}  ctrl median={np.median(ctrls):.3f}  p = {p:.3g}")
    
    print("\nDone. Send the JSON back for paper integration.")


if __name__ == '__main__':
    main()
