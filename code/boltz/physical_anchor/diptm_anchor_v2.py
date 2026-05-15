#!/usr/bin/env python3
"""Fixed: gemmi API + data sanity checks."""
import os, sys, json, glob, csv
from collections import defaultdict
import numpy as np
import gemmi
from scipy.stats import spearmanr, mannwhitneyu

try: import freesasa; HAS_FREESASA = True
except ImportError: HAS_FREESASA = False

BOLTZ_DIR = '/root/autodl-tmp/boltz_rerun'
CASE_TSV  = os.path.join(BOLTZ_DIR, 'case_variants.tsv')
CTRL_TSV  = os.path.join(BOLTZ_DIR, 'control_variants.tsv')
OUTPUT    = '/root/autodl-tmp/mechanism/dipTM_physical_metrics_SP1.json'
N_PROTEIN = 86

# Standard AA 3-letter codes (replaces res.is_amino_acid())
AA_CODES = {'ALA','ARG','ASN','ASP','CYS','GLU','GLN','GLY','HIS','ILE',
            'LEU','LYS','MET','PHE','PRO','SER','THR','TRP','TYR','VAL',
            'MSE','SEC','PYL'}  # MSE = selenomethionine, common in PDB
# DNA codes
DNA_CODES = {'DA','DT','DG','DC','DN','DU'}
# RNA / single-letter (Boltz sometimes uses these)
NUC_SHORT = {'A','T','G','C','U','N'}

def find_cif_json(rsid, allele):
    base = os.path.join(BOLTZ_DIR, 'retest', rsid, allele)
    cifs = sorted(glob.glob(os.path.join(base, '**', f'{rsid}_{allele}_model_0.cif'), recursive=True))
    if not cifs: return None, None
    cif = cifs[0]
    j = os.path.join(os.path.dirname(cif), f'confidence_{rsid}_{allele}_model_0.json')
    return cif, (j if os.path.exists(j) else None)

def get_iptm(jp):
    if not jp or not os.path.exists(jp): return None
    with open(jp) as f: d = json.load(f)
    for k in ('iptm','iPTM','confidence_iptm','iptm_score'):
        if k in d:
            v = d[k]; return float(v[0]) if isinstance(v,list) else float(v)
    return None

def load_complex(cif):
    """Returns (protein_atoms, dna_atoms) lists of (resid, atom_name, np.array(xyz))."""
    s = gemmi.read_structure(str(cif))
    p, d = [], []
    for model in s:
        for chain in model:
            for res in chain:
                rn = res.name.strip().upper()
                is_prot = rn in AA_CODES
                is_dna  = rn in DNA_CODES or (rn in NUC_SHORT and len(rn) == 1)
                if not (is_prot or is_dna): continue
                for at in res:
                    pos = np.array([at.pos.x, at.pos.y, at.pos.z])
                    if is_prot: p.append((res.seqid.num, at.name, pos))
                    else:       d.append((res.seqid.num, at.name, pos))
        break
    return p, d

def contact_map(pa, da, cutoff=6.0):
    pres = sorted(set(a[0] for a in pa))
    bps  = sorted(set(a[0] for a in da))
    pp = defaultdict(list); dp = defaultdict(list)
    for r,n,x in pa: pp[r].append(x)
    for r,n,x in da: dp[r].append(x)
    cm = np.zeros((len(pres), len(bps)), dtype=np.int8)
    p_i = {r:i for i,r in enumerate(pres)}
    b_i = {r:i for i,r in enumerate(bps)}
    for rp in pres:
        ps = np.array(pp[rp])
        if ps.size == 0: continue
        for rd in bps:
            ds = np.array(dp[rd])
            if ds.size == 0: continue
            mind = np.sqrt(((ps[:,None]-ds[None,:])**2).sum(-1)).min()
            if mind < cutoff: cm[p_i[rp], b_i[rd]] = 1
    return cm, pres, bps

def m1(cm_r, cm_a):
    diff = cm_r.astype(np.int16) - cm_a.astype(np.int16)
    return float(np.sqrt((diff**2).sum()))

def m2(cif_r, cif_a):
    if not HAS_FREESASA: return float('nan')
    try:
        sr = freesasa.Calc().calculate(freesasa.Structure(str(cif_r))).totalArea()
        sa = freesasa.Calc().calculate(freesasa.Structure(str(cif_a))).totalArea()
        return float(abs(sr - sa))
    except Exception: return float('nan')

def m3(jr, ja, npr):
    try:
        with open(jr) as f: r = json.load(f)
        with open(ja) as f: a = json.load(f)
        pae_r = np.array(r.get('pae', [])); pae_a = np.array(a.get('pae', []))
        if pae_r.size == 0 or pae_a.size == 0: return float('nan')
        # off-diagonal protein-DNA block
        if pae_r.shape[0] <= npr: return float('nan')
        return float(np.median(pae_r[:npr, npr:]) - np.median(pae_a[:npr, npr:]))
    except Exception: return float('nan')

def m4(jr, ja, ir, ia):
    try:
        with open(jr) as f: r = json.load(f)
        with open(ja) as f: a = json.load(f)
        pl_r = np.array(r.get('plddt', [])); pl_a = np.array(a.get('plddt', []))
        if pl_r.size == 0 or pl_a.size == 0: return float('nan')
        ix_r = [x-1 for x in ir if 0 < x <= len(pl_r)]
        ix_a = [x-1 for x in ia if 0 < x <= len(pl_a)]
        if not ix_r or not ix_a: return float('nan')
        return float(pl_r[ix_r].mean() - pl_a[ix_a].mean())
    except Exception: return float('nan')

def m5(p_r, p_a):
    ca_r = np.array([x[2] for x in p_r if x[1].strip() == 'CA'])
    ca_a = np.array([x[2] for x in p_a if x[1].strip() == 'CA'])
    n = min(len(ca_r), len(ca_a))
    if n < 5: return float('nan')
    P = ca_r[:n] - ca_r[:n].mean(0); Q = ca_a[:n] - ca_a[:n].mean(0)
    H = P.T @ Q; U,S,Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1,1,d]) @ U.T
    return float(np.sqrt(((P - Q@R.T)**2).sum(1).mean()))

# ===== LOAD =====
print("="*60)
manifest = []
for path, group in [(CASE_TSV,'case'), (CTRL_TSV,'control')]:
    with open(path) as f:
        for row in csv.DictReader(f, delimiter='\t'):
            row['_group'] = group; manifest.append(row)
print(f"Loaded {len(manifest)} variants from TSV")

# ===== AUDIT cif AVAILABILITY =====
print("\nAuditing cif availability ...")
n_have = 0; n_miss = 0
for v in manifest:
    rsid = v['rs_id'].strip()
    cif_r,_ = find_cif_json(rsid, 'ref')
    cif_a,_ = find_cif_json(rsid, 'alt')
    if cif_r and cif_a: n_have += 1
    else: n_miss += 1
print(f"  Have both ref+alt cif: {n_have}/{len(manifest)}")
print(f"  Missing one or both:   {n_miss}/{len(manifest)}")

# ===== TEST FIRST cif (sanity check residue parsing) =====
print("\nSanity check: parsing first available cif ...")
test_v = next((v for v in manifest if find_cif_json(v['rs_id'].strip(),'ref')[0]), None)
if test_v:
    cif,_ = find_cif_json(test_v['rs_id'].strip(),'ref')
    p,d = load_complex(cif)
    print(f"  cif: {cif}")
    print(f"  Protein atoms: {len(p)}, residues: {len(set(a[0] for a in p))}")
    print(f"  DNA atoms: {len(d)}, residues: {len(set(a[0] for a in d))}")
    if len(p) == 0 or len(d) == 0:
        print("  ERROR: parser failed. Dumping unique residue names:")
        s = gemmi.read_structure(str(cif))
        rnames = set()
        for m in s:
            for c in m:
                for r in c:
                    rnames.add(r.name.strip())
            break
        print(f"  Residue names found: {sorted(rnames)}")
        sys.exit(1)
print()

# ===== MAIN LOOP =====
results = []
for i, v in enumerate(manifest):
    rsid = v['rs_id'].strip()
    cif_r, json_r = find_cif_json(rsid, 'ref')
    cif_a, json_a = find_cif_json(rsid, 'alt')
    if not cif_r or not cif_a:
        continue  # already counted in audit
    try:
        p_r, d_r = load_complex(cif_r)
        p_a, d_a = load_complex(cif_a)
        if not p_r or not d_r or not p_a or not d_a:
            print(f"[{i+1}/{len(manifest)}] {rsid} ({v['_group']}) EMPTY parse")
            continue
        cm_r, pres_r, _ = contact_map(p_r, d_r)
        cm_a, pres_a, _ = contact_map(p_a, d_a)
        ir = [pres_r[k] for k in range(len(pres_r)) if cm_r[k].sum()>0]
        ia = [pres_a[k] for k in range(len(pres_a)) if cm_a[k].sum()>0]
        v1 = m1(cm_r, cm_a)
        v2 = m2(cif_r, cif_a)
        v3 = m3(json_r, json_a, N_PROTEIN) if json_r and json_a else float('nan')
        v4 = m4(json_r, json_a, ir, ia)   if json_r and json_a else float('nan')
        v5 = m5(p_r, p_a)
        ipt_r = get_iptm(json_r); ipt_a = get_iptm(json_a)
        d_ipt = abs(ipt_r - ipt_a) if (ipt_r is not None and ipt_a is not None) else float('nan')
        results.append({
            'rs_id': rsid, 'group': v['_group'], 'tf': 'SP1',
            'v5_score': float(v.get('v5_score', 0)),
            'in_sp1_motif': v.get('in_sp1_motif','') == 'True',
            'iptm_ref': ipt_r, 'iptm_alt': ipt_a, 'delta_iptm': d_ipt,
            'M1_contact_diff': v1, 'M2_SASA_shift': v2,
            'M3_pAE_redist':   v3, 'M4_pLDDT_diff': v4, 'M5_RMSD': v5,
            'n_iface_res': len(set(ir) | set(ia)),
        })
        print(f"[{i+1}/{len(manifest)}] {rsid} ({v['_group']}) OK |dipTM|={d_ipt:.3f} M1={v1:.2f} M5={v5:.2f}")
    except Exception as e:
        print(f"[{i+1}/{len(manifest)}] {rsid} FAILED: {e}")

with open(OUTPUT, 'w') as f: json.dump(results, f, indent=2)
print(f"\nSaved {len(results)} records to {OUTPUT}")

if len(results) < 5:
    print("Too few results for stats."); sys.exit(0)

# ===== STATS =====
print("\n" + "="*70)
print("SPEARMAN with |dipTM|")
print("="*70)
diptm = np.array([r['delta_iptm'] for r in results])
spear = {}
for m in ['M1_contact_diff','M2_SASA_shift','M3_pAE_redist','M4_pLDDT_diff','M5_RMSD']:
    vals = np.array([r[m] for r in results])
    mask = np.isfinite(vals) & np.isfinite(diptm)
    if mask.sum() < 5: continue
    rho, p = spearmanr(vals[mask], diptm[mask])
    spear[m] = {'rho':float(rho),'p':float(p),'n':int(mask.sum())}
    sig = '***' if p<0.001 else '**' if p<0.01 else '*' if p<0.05 else 'n.s.'
    print(f"  {m:25s} rho={rho:+.3f}  p={p:.4g}  n={mask.sum():3d}  {sig}")

print("\n" + "="*70)
print("CASE vs CONTROL (Mann-Whitney U)")
print("="*70)
mw = {}
for m in ['M1_contact_diff','M2_SASA_shift','M3_pAE_redist','M4_pLDDT_diff','M5_RMSD','delta_iptm']:
    cs = [r[m] for r in results if r['group']=='case'    and np.isfinite(r[m])]
    ct = [r[m] for r in results if r['group']=='control' and np.isfinite(r[m])]
    if len(cs)<5 or len(ct)<5: continue
    U,p = mannwhitneyu(cs, ct, alternative='two-sided')
    psd = np.sqrt((np.std(cs,ddof=1)**2 + np.std(ct,ddof=1)**2)/2)
    d = (np.mean(cs)-np.mean(ct))/psd if psd > 0 else 0
    mw[m] = {'case_med':float(np.median(cs)),'ctrl_med':float(np.median(ct)),
              'U':float(U),'p':float(p),'cohen_d':float(d),
              'n_case':len(cs),'n_ctrl':len(ct)}
    sig = '***' if p<0.001 else '**' if p<0.01 else '*' if p<0.05 else 'n.s.'
    print(f"  {m:25s} case_med={np.median(cs):+.3f}  ctrl_med={np.median(ct):+.3f}  d={d:+.2f}  p={p:.4g}  {sig}")

with open(OUTPUT.replace('.json','_summary.json'),'w') as f:
    json.dump({'n_total':len(results),
                'n_case':sum(1 for r in results if r['group']=='case'),
                'n_control':sum(1 for r in results if r['group']=='control'),
                'spearman_with_dipTM':spear,'case_vs_control':mw}, f, indent=2)
print(f"\nSummary -> {OUTPUT.replace('.json','_summary.json')}")
