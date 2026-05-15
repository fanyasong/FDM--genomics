#!/usr/bin/env python3
"""
|Δ-ipTM| Physical Anchoring — adapted to autodl directory structure.
Single-script analysis: builds variant table + computes 5 structural
metrics + correlates with |Δ-ipTM| + case/control comparison.
"""
import os, sys, json, glob, csv
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np

# ============ CONFIG ============
BOLTZ_DIR = '/root/autodl-tmp/boltz_rerun'
CASE_TSV  = os.path.join(BOLTZ_DIR, 'case_variants.tsv')
CTRL_TSV  = os.path.join(BOLTZ_DIR, 'control_variants.tsv')
OUTPUT    = '/root/autodl-tmp/mechanism/dipTM_physical_metrics_SP1.json'
N_PROTEIN = 86  # SP1 DBD length

# ============ DEPENDENCIES ============
try: import gemmi; HAS_GEMMI = True
except ImportError:
    print("Installing gemmi..."); os.system("pip install gemmi --break-system-packages -q")
    import gemmi; HAS_GEMMI = True
try: from scipy.stats import spearmanr, mannwhitneyu; HAS_SCIPY = True
except ImportError:
    os.system("pip install scipy --break-system-packages -q")
    from scipy.stats import spearmanr, mannwhitneyu; HAS_SCIPY = True
try: import freesasa; HAS_FREESASA = True
except ImportError: HAS_FREESASA = False; print("WARN: freesasa missing — M2 will be NaN")

# ============ HELPERS ============
def find_cif_json(rsid, allele):
    """Find model_0.cif and confidence json for given rsid+allele."""
    base = os.path.join(BOLTZ_DIR, 'retest', rsid, allele)
    cifs = sorted(glob.glob(os.path.join(base, '**', f'{rsid}_{allele}_model_0.cif'), recursive=True))
    if not cifs: return None, None
    cif = cifs[0]
    j = os.path.join(os.path.dirname(cif), f'confidence_{rsid}_{allele}_model_0.json')
    return cif, (j if os.path.exists(j) else None)

def get_iptm(json_path):
    if not json_path or not os.path.exists(json_path): return None
    with open(json_path) as f: d = json.load(f)
    for k in ('iptm','iPTM','confidence_iptm','iptm_score'):
        if k in d:
            v = d[k]; return float(v[0]) if isinstance(v, list) else float(v)
    return None

def load_complex(cif):
    s = gemmi.read_structure(str(cif)); s.setup_entities()
    p, d = [], []
    for model in s:
        for chain in model:
            for res in chain:
                rn = res.name.upper()
                is_dna  = rn in ('DA','DT','DG','DC','DN','A','T','G','C') and len(rn) <= 2
                is_prot = res.is_amino_acid()
                if is_dna:
                    for at in res: d.append((res.seqid.num, at.name,
                        np.array([at.pos.x, at.pos.y, at.pos.z])))
                elif is_prot:
                    for at in res: p.append((res.seqid.num, at.name,
                        np.array([at.pos.x, at.pos.y, at.pos.z])))
        break
    return p, d

def contact_map(p_atoms, d_atoms, cutoff=6.0):
    pres = sorted(set(a[0] for a in p_atoms))
    bps  = sorted(set(a[0] for a in d_atoms))
    p_pos = defaultdict(list); d_pos = defaultdict(list)
    for r,n,pos in p_atoms: p_pos[r].append(pos)
    for r,n,pos in d_atoms: d_pos[r].append(pos)
    cm = np.zeros((len(pres), len(bps)), dtype=np.int8)
    p_idx = {r:i for i,r in enumerate(pres)}
    b_idx = {r:i for i,r in enumerate(bps)}
    for rp in pres:
        ps = np.array(p_pos[rp])
        for rd in bps:
            ds = np.array(d_pos[rd])
            if ps.size == 0 or ds.size == 0: continue
            mind = np.sqrt(((ps[:,None] - ds[None,:])**2).sum(-1)).min()
            if mind < cutoff: cm[p_idx[rp], b_idx[rd]] = 1
    return cm, pres, bps

def m1_contact_diff(cm_r, cm_a):
    diff = cm_r.astype(np.int16) - cm_a.astype(np.int16)
    return float(np.sqrt((diff**2).sum()))

def m2_sasa(cif_r, cif_a):
    if not HAS_FREESASA: return float('nan')
    try:
        sr = freesasa.Calc().calculate(freesasa.Structure(str(cif_r))).totalArea()
        sa = freesasa.Calc().calculate(freesasa.Structure(str(cif_a))).totalArea()
        return float(abs(sr - sa))
    except Exception as e:
        return float('nan')

def m3_pae(jr, ja, npr):
    try:
        with open(jr) as f: r = json.load(f)
        with open(ja) as f: a = json.load(f)
        pae_r = np.array(r.get('pae', [])); pae_a = np.array(a.get('pae', []))
        if pae_r.size == 0 or pae_a.size == 0: return float('nan')
        # off-diagonal protein-DNA block
        pd_r = pae_r[:npr, npr:]; pd_a = pae_a[:npr, npr:]
        if pd_r.size == 0: return float('nan')
        return float(np.median(pd_r) - np.median(pd_a))
    except Exception: return float('nan')

def m4_plddt(jr, ja, iface_r, iface_a):
    try:
        with open(jr) as f: r = json.load(f)
        with open(ja) as f: a = json.load(f)
        pl_r = np.array(r.get('plddt', [])); pl_a = np.array(a.get('plddt', []))
        if pl_r.size == 0 or pl_a.size == 0: return float('nan')
        ix_r = [x-1 for x in iface_r if 0 < x <= len(pl_r)]
        ix_a = [x-1 for x in iface_a if 0 < x <= len(pl_a)]
        if not ix_r or not ix_a: return float('nan')
        return float(pl_r[ix_r].mean() - pl_a[ix_a].mean())
    except Exception: return float('nan')

def m5_rmsd(p_r, p_a):
    ca_r = np.array([x[2] for x in p_r if x[1] == 'CA'])
    ca_a = np.array([x[2] for x in p_a if x[1] == 'CA'])
    n = min(len(ca_r), len(ca_a))
    if n < 5: return float('nan')
    P = ca_r[:n] - ca_r[:n].mean(0); Q = ca_a[:n] - ca_a[:n].mean(0)
    H = P.T @ Q; U,S,Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1,1,d]) @ U.T
    return float(np.sqrt(((P - Q@R.T)**2).sum(1).mean()))

# ============ LOAD VARIANTS ============
print("="*60)
print("Loading SP1 case + control variants ...")
manifest = []
for path, group in [(CASE_TSV, 'case'), (CTRL_TSV, 'control')]:
    with open(path) as f:
        reader = csv.DictReader(f, delimiter='\t')
        for row in reader:
            row['_group'] = group
            manifest.append(row)
print(f"Loaded {len(manifest)} variants")

# ============ MAIN LOOP ============
results = []
for i, v in enumerate(manifest):
    rsid = v['rs_id'].strip()
    print(f"[{i+1}/{len(manifest)}] {rsid} ({v['_group']})", end=' ', flush=True)
    
    cif_r, json_r = find_cif_json(rsid, 'ref')
    cif_a, json_a = find_cif_json(rsid, 'alt')
    if not cif_r or not cif_a:
        print("MISSING cif"); continue
    
    try:
        p_r, d_r = load_complex(cif_r)
        p_a, d_a = load_complex(cif_a)
        cm_r, pres_r, bps_r = contact_map(p_r, d_r)
        cm_a, pres_a, bps_a = contact_map(p_a, d_a)
        iface_r = [pres_r[i] for i in range(len(pres_r)) if cm_r[i].sum() > 0]
        iface_a = [pres_a[i] for i in range(len(pres_a)) if cm_a[i].sum() > 0]
        
        m1 = m1_contact_diff(cm_r, cm_a)
        m2 = m2_sasa(cif_r, cif_a)
        m3 = m3_pae(json_r, json_a, N_PROTEIN) if json_r and json_a else float('nan')
        m4 = m4_plddt(json_r, json_a, iface_r, iface_a) if json_r and json_a else float('nan')
        m5 = m5_rmsd(p_r, p_a)
        
        ipt_r = get_iptm(json_r); ipt_a = get_iptm(json_a)
        d_ipt = abs(ipt_r - ipt_a) if (ipt_r and ipt_a) else float('nan')
        
        results.append({
            'rs_id': rsid, 'group': v['_group'], 'tf': 'SP1',
            'v5_score': float(v.get('v5_score', 0)),
            'in_sp1_motif': v.get('in_sp1_motif', '') == 'True',
            'iptm_ref': ipt_r, 'iptm_alt': ipt_a, 'delta_iptm': d_ipt,
            'M1_contact_diff': m1, 'M2_SASA_shift': m2,
            'M3_pAE_redist':   m3, 'M4_pLDDT_diff': m4,
            'M5_RMSD':          m5,
            'n_interface_res':  len(set(iface_r) | set(iface_a)),
        })
        print(f"OK |dipTM|={d_ipt:.3f} M1={m1:.2f} M5={m5:.2f}")
    except Exception as e:
        print(f"FAILED: {e}"); continue

# ============ SAVE + ANALYSE ============
with open(OUTPUT, 'w') as f: json.dump(results, f, indent=2)
print(f"\nSaved {len(results)} records to {OUTPUT}")

if len(results) < 5:
    print("Too few results for analysis."); sys.exit(0)

print("\n" + "="*70)
print("SPEARMAN CORRELATION with |Δ-ipTM|")
print("="*70)
diptm = np.array([r['delta_iptm'] for r in results])
spear_results = {}
for m in ['M1_contact_diff','M2_SASA_shift','M3_pAE_redist','M4_pLDDT_diff','M5_RMSD']:
    vals = np.array([r[m] for r in results])
    mask = np.isfinite(vals) & np.isfinite(diptm)
    if mask.sum() < 5:
        print(f"  {m:25s}: n<5, skip"); continue
    rho, p = spearmanr(vals[mask], diptm[mask])
    spear_results[m] = {'rho': float(rho), 'p': float(p), 'n': int(mask.sum())}
    sig = '***' if p<0.001 else ('**' if p<0.01 else ('*' if p<0.05 else 'n.s.'))
    print(f"  {m:25s}: rho = {rho:+.3f}  p = {p:.4g}  n = {mask.sum():3d}  {sig}")

print("\n" + "="*70)
print("CASE vs CONTROL (Mann-Whitney U)")
print("="*70)
mw_results = {}
for m in ['M1_contact_diff','M2_SASA_shift','M3_pAE_redist','M4_pLDDT_diff','M5_RMSD','delta_iptm']:
    cs = [r[m] for r in results if r['group']=='case'    and np.isfinite(r[m])]
    ct = [r[m] for r in results if r['group']=='control' and np.isfinite(r[m])]
    if len(cs) < 5 or len(ct) < 5:
        print(f"  {m:25s}: n<5, skip"); continue
    U, p = mannwhitneyu(cs, ct, alternative='two-sided')
    # Cohen's d
    pooled_sd = np.sqrt(((np.std(cs,ddof=1)**2 + np.std(ct,ddof=1)**2)/2))
    d = (np.mean(cs) - np.mean(ct))/pooled_sd if pooled_sd > 0 else 0
    mw_results[m] = {'case_med': float(np.median(cs)), 'ctrl_med': float(np.median(ct)),
                      'U': float(U), 'p': float(p), 'cohen_d': float(d),
                      'n_case': len(cs), 'n_ctrl': len(ct)}
    sig = '***' if p<0.001 else ('**' if p<0.01 else ('*' if p<0.05 else 'n.s.'))
    print(f"  {m:25s}: case_med={np.median(cs):+.3f}  ctrl_med={np.median(ct):+.3f}  d={d:+.2f}  p={p:.4g}  {sig}")

# Save summary
summary = {
    'n_total': len(results), 'n_case': sum(1 for r in results if r['group']=='case'),
    'n_control': sum(1 for r in results if r['group']=='control'),
    'spearman_with_dipTM': spear_results, 'case_vs_control': mw_results,
}
summary_path = OUTPUT.replace('.json','_summary.json')
with open(summary_path, 'w') as f: json.dump(summary, f, indent=2)
print(f"\nSummary saved to: {summary_path}")
print("\n" + "="*70)
print("INTERPRETATION GUIDE")
print("="*70)
print("If M1 (contact diff) and M5 (RMSD) Spearman rho > 0.3 (p<0.01):")
print("  → |Δ-ipTM| reflects real geometry change. PHYSICAL ANCHOR: STRONG.")
print("If only M3/M4 (pAE/pLDDT) significant:")
print("  → |Δ-ipTM| = model self-confidence, not geometry.")
print("  → Still publishable; reframe paper definition.")
print("Send both JSON files back for paper integration.")
