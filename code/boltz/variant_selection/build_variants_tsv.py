#!/usr/bin/env python3
"""
Helper: build variants TSV for dipTM_physical_anchor.py by walking
the existing Boltz output directory on autodl and pairing REF/ALT runs.

Boltz output layout (typical):
  boltz_rerun/
    SP1_case_001_REF/
      predictions/
        boltz_predictions/
          model_0.cif
          confidence_model_0.json
    SP1_case_001_ALT/
      predictions/
        ...

USAGE:
    python3 build_variants_tsv.py \\
        --boltz_dir /root/autodl-tmp/boltz_rerun \\
        --tf SP1 \\
        --output_tsv case_control_SP1.tsv
"""
import argparse, json, os, glob, csv
from pathlib import Path


def find_pair(boltz_dir, prefix, allele):
    """Find the cif + json for a given run prefix + REF/ALT."""
    run_name = f"{prefix}_{allele}"
    pattern = os.path.join(boltz_dir, run_name, '**', '*.cif')
    cifs = sorted(glob.glob(pattern, recursive=True))
    if not cifs: return None, None
    cif = cifs[0]
    json_path = cif.replace('.cif', '.json').replace('model_', 'confidence_model_')
    if not os.path.exists(json_path):
        # try alternate naming
        json_alt = os.path.join(os.path.dirname(cif), 'confidence_model_0.json')
        if os.path.exists(json_alt): json_path = json_alt
    return cif, (json_path if os.path.exists(json_path) else None)


def get_iptm(json_path):
    if not json_path or not os.path.exists(json_path): return None
    with open(json_path) as f:
        d = json.load(f)
    return d.get('iptm') or d.get('iPTM') or d.get('confidence_iptm')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--boltz_dir', required=True)
    ap.add_argument('--tf', default='SP1', help='TF prefix (e.g. SP1, CTCF, EGR1, GR, MAX)')
    ap.add_argument('--output_tsv', required=True)
    args = ap.parse_args()
    
    # Discover runs by listing top-level dirs matching {TF}_{group}_{id}_REF/ALT
    candidates = sorted(set(
        os.path.basename(p).rsplit('_', 1)[0]
        for p in glob.glob(os.path.join(args.boltz_dir, f'{args.tf}_*'))
        if os.path.isdir(p)
    ))
    print(f"Found {len(candidates)} unique variant prefixes for {args.tf}")
    
    rows = []
    for prefix in candidates:
        # parse group from prefix: SP1_case_001 -> group=case
        parts = prefix.split('_')
        if len(parts) < 3: continue
        tf, group, vid = parts[0], parts[1], '_'.join(parts[2:])
        if group not in ('case', 'control'): continue
        
        cif_ref, json_ref = find_pair(args.boltz_dir, prefix, 'REF')
        cif_alt, json_alt = find_pair(args.boltz_dir, prefix, 'ALT')
        
        if not cif_ref or not cif_alt: 
            print(f"  SKIP {prefix}: missing cif")
            continue
        
        iptm_ref = get_iptm(json_ref) if json_ref else None
        iptm_alt = get_iptm(json_alt) if json_alt else None
        d_iptm = abs(iptm_ref - iptm_alt) if (iptm_ref and iptm_alt) else None
        
        rows.append({
            'variant_id': prefix,
            'tf': tf,
            'group': group,
            'iptm_ref': iptm_ref,
            'iptm_alt': iptm_alt,
            'delta_iptm': d_iptm,
            'cif_ref_path': cif_ref,
            'cif_alt_path': cif_alt,
            'json_ref_path': json_ref or '',
            'json_alt_path': json_alt or '',
        })
    
    with open(args.output_tsv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else
                            ['variant_id','tf','group','iptm_ref','iptm_alt','delta_iptm',
                             'cif_ref_path','cif_alt_path','json_ref_path','json_alt_path'],
                            delimiter='\t')
        w.writeheader()
        w.writerows(rows)
    
    print(f"\nWrote {len(rows)} rows to {args.output_tsv}")
    print(f"Cases:    {sum(1 for r in rows if r['group']=='case')}")
    print(f"Controls: {sum(1 for r in rows if r['group']=='control')}")


if __name__ == '__main__':
    main()
