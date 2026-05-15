"""Universal ipTM loader. Handles all 3 directory structures we have."""
import json, re
from pathlib import Path
import numpy as np
import pandas as pd

def load_iptm_universal(tf, root_dir):
    """Walks the entire tree, picks up confidence_*.json, infers REF vs ALT,
    indexes by rs_id (rsXXXXX). Works for SP1/CTCF (variants/<rs>/{ref,alt}/...)
    AND for GR/MAX (variants_gr/var_<rs>/...)."""
    root = Path(root_dir)
    if not root.exists():
        return pd.DataFrame()

    rs_data = {}  # rs_id -> {'REF': [iptms], 'ALT': [iptms]}
    for jf in root.rglob('confidence_*.json'):
        try:
            d = json.load(open(jf))
            iptm = d.get('iptm', None)
            if iptm is None: continue
        except:
            continue

        # Infer rs_id and allele from path
        s = str(jf).lower()
        # rs_id: rs followed by digits
        m = re.search(r'rs(\d+)', s)
        if not m: continue
        rs = 'rs' + m.group(1)
        # allele: look for /ref/ or _ref_ vs /alt/ or _alt_
        if '/ref/' in s or '_ref_' in s or '_ref/' in s:
            allele = 'REF'
        elif '/alt/' in s or '_alt_' in s or '_alt/' in s:
            allele = 'ALT'
        else:
            continue
        rs_data.setdefault(rs, {'REF': [], 'ALT': []})[allele].append(iptm)

    rows = []
    for rs, d in rs_data.items():
        if d['REF'] and d['ALT']:
            delta = abs(np.mean(d['REF']) - np.mean(d['ALT']))
            rows.append({'rs_id': rs,
                f'delta_iptm_{tf.lower()}': delta,
                f'iptm_ref_{tf.lower()}': float(np.mean(d['REF'])),
                f'iptm_alt_{tf.lower()}': float(np.mean(d['ALT'])),
                f'n_ref_{tf.lower()}': len(d['REF']),
                f'n_alt_{tf.lower()}': len(d['ALT'])})
    return pd.DataFrame(rows)

# Quick test if run directly
if __name__ == '__main__':
    for tf, dirname in [('SP1','variants'), ('CTCF','variants_ctcf'),
                        ('GR','variants_gr'), ('MAX','variants_max')]:
        df = load_iptm_universal(tf, f'/root/autodl-tmp/boltz_rerun/{dirname}')
        print(f'{tf:5s} ({dirname:20s}): {len(df)} variants found')
        if len(df) > 0:
            print(f'  example: {df.iloc[0].to_dict()}')
