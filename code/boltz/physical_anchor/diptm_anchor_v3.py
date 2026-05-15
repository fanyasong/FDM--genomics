#!/usr/bin/env python3
"""
v3: Read pAE/pLDDT from npz files (Boltz format) + use Boltz built-in
interface confidence (complex_iplddt, complex_ipde) as orthogonal metrics.
"""
import os, sys, json, glob, csv
from collections import defaultdict
import numpy as np
import gemmi
from scipy.stats import spearmanr, mannwhitneyu

try: import freesasa; HAS_FREESASA = True
except ImportError: HAS_FREESASA = False

# Will be set by command-line / autodetect
BOLTZ_DIR = '/root/autodl-tmp/boltz_rerun'
CASE_TSV  = os.path.join(BOLTZ_DIR, 'case_variants.tsv')
CTRL_TSV  = os.path.join(BOLTZ_DIR, 'control_variants.tsv')
OUTPUT    = '/root/autodl-tmp/mechanism/dipTM_physical_metrics_SP1.json'
N_PROTEIN = 86

AA_CODES = {'ALA','ARG','ASN','ASP','CYS','GLU','GLN','GLY','HIS','ILE',
            'LEU','LYS','MET','PHE','PRO','SER','THR','TRP','TYR','VAL',
            'MSE','SEC','PYL'}
DNA_CODES = {'DA','DT','DG','DC','DN','DU'}
NUC_SHORT = {'A','T','G','C','U','N'}

# ===== Auto-discover ALL cif locations (not just retest/) =====
def find_all_variant_dirs():
    """Find every {rsid}_{ref|alt}_model_0.cif anywhere in BOLTZ_DIR."""
    found = defaultdict(dict)  # found[rsid][allele] = {'cif': path, 'json': path, 'npz_pae': path, 'npz_plddt': path}
    pattern = os.path.join(BOLTZ_DIR, '**', '*_model_0.cif')
    for cif in glob.glob(pattern, recursive=True):
        bn = os.path.basename(cif)
        # parse: rsXXXX_ref_model_0.cif or rsXXXX_alt_model_0.cif
        if not bn.startswith('rs'): continue
        # split last _model from name
        stem = bn.replace('_model_0.cif', '')
        # stem = rsXXXX_ref or rsXXXX_alt
        if not (stem.endswith('_ref') or stem.endswith('_alt')): continue
        allele = 'ref' if stem.endswith('_ref') else 'alt'
        rsid = stem[:-4]  # strip _ref or _alt
        d = os.path.dirname(cif)
        files = {
            'cif':       cif,
            'json':      os.path.join(d, f'confidence_{stem}_model_0.json'),
            'npz_pae':   os.path.join(d, f'pae_{stem}_model_0.npz'),
            'npz_plddt': os.path.join(d, f'plddt_{stem}_model_0.npz'),
            'npz_pde':   os.path.join(d, f'pde_{stem}_model_0.npz'),
        }
        # only keep files that actually exist
        files = {k: v for k, v in files.items() if os.path.exists(v) or k == 'cif'}
        # prefer the path under /retest/ if multiple (most recent)
        if allele not in found[rsid] or '/retest/' in cif:
            found[rsid][allele] = files
    return found

def get_iptm_and_iface(jp):
    if not jp or not os.path.exists(jp): return None, None, None
    with open(jp) as f: d = json.load(f)
    iptm = float(d.get('iptm', 0)) if 'iptm' in d else None
    iplddt = float(d.get('complex_iplddt', 0)) if 'complex_iplddt' in d else None
    ipde = float(d.get('complex_ipde', 0)) if 'complex_ipde' in d else None
    return iptm, iplddt, ipde

def load_complex(cif):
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
                    if is_prot: p.append((res.seqid.num, at.name.strip(), pos))
                    else:       d.append((res.seqid.num, at.name.strip(), pos))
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

def load_npz_array(npz_path):
    """Load a single array from npz (key may vary)."""
    if not npz_path or not os.path.exists(npz_path): return None
    try:
        arr = np.load(npz_path)
        # try common keys
        for k in arr.files:
            v = arr[k]
            if v.ndim >= 1: return v
        return None
    except Exception:
        return None

def m3_from_npz(npz_r, npz_a, npr):
    """pAE off-diagonal protein-DNA block redistribution."""
    pae_r = load_npz_array(npz_r); pae_a = load_npz_array(npz_a)
    if pae_r is None or pae_a is None: return float('nan')
    if pae_r.ndim != 2 or pae_r.shape[0] <= npr: return float('nan')
    return float(np.median(pae_r[:npr, npr:]) - np.median(pae_a[:npr, npr:]))

def m4_from_npz(npz_r, npz_a, iface_r, iface_a):
    """pLDDT diff at interface residues."""
    pl_r = load_npz_array(npz_r); pl_a = load_npz_array(npz_a)
    if pl_r is None or pl_a is None: return float('nan')
    pl_r = pl_r.flatten(); pl_a = pl_a.flatten()
    ix_r = [x-1 for x in iface_r if 0 < x <= len(pl_r)]
    ix_a = [x-1 for x in iface_a if 0 < x <= len(pl_a)]
    if not ix_r or not ix_a: return float('nan')
    return float(pl_r[ix_r].mean() - pl_a[ix_a].mean())

def m5(p_r, p_a):
    ca_r = np.array([x[2] for x in p_r if x[1] == 'CA'])
    ca_a = np.array([x[2] for x in p_a if x[1] == 'CA'])
    n = min(len(ca_r), len(ca_a))
    if n < 5: return float('nan')
    P = ca_r[:n] - ca_r[:n].mean(0); Q = ca_a[:n] - ca_a[:n].mean(0)
    H = P.T @ Q; U,S,Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1,1,d]) @ U.T
    return float(np.sqrt(((P - Q@R.T)**2).sum(1).mean()))

# ===== LOAD MANIFEST =====
print("="*70)
manifest = []
for path, group in [(CASE_TSV,'case'), (CTRL_TSV,'control')]:
    with open(path) as f:
        for row in csv.DictReader(f, delimiter='\t'):
            row['_group'] = group; manifest.append(row)
print(f"Loaded {len(manifest)} variants from TSV")

# ===== AUTO-DISCOVER cif LOCATIONS =====
print("\nAuto-discovering Boltz output locations across BOLTZ_DIR ...")
all_dirs = find_all_variant_dirs()
print(f"  Found {len(all_dirs)} unique rsIDs with at least one cif")
n_complete = sum(1 for k,v in all_dirs.items() if 'ref' in v and 'alt' in v)
print(f"  Of those, {n_complete} have BOTH ref + alt cif")

# Show which TSV variants now match
manifest_rsids = set(v['rs_id'].strip() for v in manifest)
matched = [r for r in manifest_rsids if r in all_dirs and 'ref' in all_dirs[r] and 'alt' in all_dirs[r]]
print(f"  TSV variants with both cif: {len(matched)}/{len(manifest)}")

if len(matched) < 10:
    print("\nWARNING: few matches. Show first 5 unmatched rsIDs and where they look in:")
    unmatched = [r for r in list(manifest_rsids)[:5] if r not in matched]
    for r in unmatched:
        print(f"  {r}: in all_dirs? {r in all_dirs}, alleles found: {list(all_dirs.get(r, {}).keys())}")

# ===== MAIN LOOP =====
results = []
print("\n" + "="*70)
print("Computing 5 structural metrics per variant ...")
print("="*70)
for i, v in enumerate(manifest):
    rsid = v['rs_id'].strip()
    if rsid not in all_dirs or 'ref' not in all_dirs[rsid] or 'alt' not in all_dirs[rsid]:
        continue
    f_r = all_dirs[rsid]['ref']; f_a = all_dirs[rsid]['alt']
    cif_r, cif_a = f_r['cif'], f_a['cif']
    json_r, json_a = f_r.get('json'), f_a.get('json')
    npae_r, npae_a = f_r.get('npz_pae'), f_a.get('npz_pae')
    nplddt_r, nplddt_a = f_r.get('npz_plddt'), f_a.get('npz_plddt')
    
    try:
        p_r, d_r = load_complex(cif_r)
        p_a, d_a = load_complex(cif_a)
        if not p_r or not d_r: continue
        cm_r, pres_r, _ = contact_map(p_r, d_r)
        cm_a, pres_a, _ = contact_map(p_a, d_a)
        ir = [pres_r[k] for k in range(len(pres_r)) if cm_r[k].sum()>0]
        ia = [pres_a[k] for k in range(len(pres_a)) if cm_a[k].sum()>0]
        v1 = m1(cm_r, cm_a)
        v2 = m2(cif_r, cif_a)
        v3 = m3_from_npz(npae_r, npae_a, N_PROTEIN)
        v4 = m4_from_npz(nplddt_r, nplddt_a, ir, ia)
        v5 = m5(p_r, p_a)
        ipt_r, ipldt_r, ipde_r = get_iptm_and_iface(json_r)
        ipt_a, ipldt_a, ipde_a = get_iptm_and_iface(json_a)
        d_ipt = abs(ipt_r - ipt_a) if (ipt_r is not None and ipt_a is not None) else float('nan')
        # Bonus M6: Δ complex_iplddt (Boltz-computed interface pLDDT differential)
        m6_iplddt = abs(ipldt_r - ipldt_a) if (ipldt_r and ipldt_a) else float('nan')
        # Bonus M7: Δ complex_ipde (Boltz-computed interface predicted distance error differential)
        m7_ipde = abs(ipde_r - ipde_a) if (ipde_r and ipde_a) else float('nan')
        
        results.append({
            'rs_id': rsid, 'group': v['_group'], 'tf': 'SP1',
            'v5_score': float(v.get('v5_score', 0)),
            'in_sp1_motif': v.get('in_sp1_motif','') == 'True',
            'iptm_ref': ipt_r, 'iptm_alt': ipt_a, 'delta_iptm': d_ipt,
            'M1_contact_diff': v1, 'M2_SASA_shift': v2,
            'M3_pAE_redist':   v3, 'M4_pLDDT_diff': v4, 'M5_RMSD': v5,
            'M6_iplddt_diff':  m6_iplddt, 'M7_ipde_diff': m7_ipde,
            'n_iface_res': len(set(ir) | set(ia)),
        })
        m4str = f"{v4:+.2f}" if np.isfinite(v4) else "NaN"
        m6str = f"{m6_iplddt:.3f}" if np.isfinite(m6_iplddt) else "NaN"
        print(f"[{i+1}/{len(manifest)}] {rsid} ({v['_group']}) |dipTM|={d_ipt:.3f} M1={v1:.1f} M3={v3 if not np.isnan(v3) else 'NaN':.3} M4={m4str} M5={v5:.1f} M6={m6str}")
    except Exception as e:
        print(f"[{i+1}/{len(manifest)}] {rsid} FAILED: {e}")

with open(OUTPUT, 'w') as f: json.dump(results, f, indent=2)
print(f"\nSaved {len(results)} records to {OUTPUT}")

if len(results) < 5:
    print("Too few results."); sys.exit(0)

# ===== STATS =====
ALL_METRICS = ['M1_contact_diff','M2_SASA_shift','M3_pAE_redist',
                'M4_pLDDT_diff','M5_RMSD','M6_iplddt_diff','M7_ipde_diff']

print("\n" + "="*70)
print("SPEARMAN with |Δ-ipTM|  (key result)")
print("="*70)
diptm = np.array([r['delta_iptm'] for r in results])
spear = {}
for m in ALL_METRICS:
    vals = np.array([r[m] for r in results])
    mask = np.isfinite(vals) & np.isfinite(diptm)
    if mask.sum() < 5: print(f"  {m:25s} skip (n<5)"); continue
    rho, p = spearmanr(vals[mask], diptm[mask])
    spear[m] = {'rho':float(rho),'p':float(p),'n':int(mask.sum())}
    sig = '***' if p<0.001 else '**' if p<0.01 else '*' if p<0.05 else 'n.s.'
    print(f"  {m:25s} rho = {rho:+.3f}  p = {p:.4g}  n = {mask.sum():3d}  {sig}")

print("\n" + "="*70)
print("CASE vs CONTROL (Mann-Whitney U)")
print("="*70)
mw = {}
for m in ALL_METRICS + ['delta_iptm']:
    cs = [r[m] for r in results if r['group']=='case'    and np.isfinite(r[m])]
    ct = [r[m] for r in results if r['group']=='control' and np.isfinite(r[m])]
    if len(cs)<5 or len(ct)<5: print(f"  {m:25s} skip (n<5)"); continue
    U, p = mannwhitneyu(cs, ct, alternative='two-sided')
    psd = np.sqrt((np.std(cs,ddof=1)**2 + np.std(ct,ddof=1)**2)/2)
    d = (np.mean(cs)-np.mean(ct))/psd if psd > 0 else 0
    mw[m] = {'case_med':float(np.median(cs)),'ctrl_med':float(np.median(ct)),
              'U':float(U),'p':float(p),'cohen_d':float(d),
              'n_case':len(cs),'n_ctrl':len(ct)}
    sig = '***' if p<0.001 else '**' if p<0.01 else '*' if p<0.05 else 'n.s.'
    print(f"  {m:25s} case={np.median(cs):+.3f} ctrl={np.median(ct):+.3f} d={d:+.2f} p={p:.4g} {sig}")

with open(OUTPUT.replace('.json','_summary.json'),'w') as f:
    json.dump({'n_total':len(results),
                'n_case':sum(1 for r in results if r['group']=='case'),
                'n_control':sum(1 for r in results if r['group']=='control'),
                'spearman_with_dipTM':spear,'case_vs_control':mw}, f, indent=2)
print(f"\nSummary -> {OUTPUT.replace('.json','_summary.json')}")
