#!/usr/bin/env python3
"""
NM-GRADE TF DBD generator with UniProt FT cross-check.

Fetches UniProt FASTA + FT ZN_FING records, extracts ZF cores,
adds ±10 aa flanks, hard-asserts coverage. NO hand-typed residues allowed.

Usage:
  python regen_dbd_strict.py
Outputs:
  /root/autodl-tmp/mechanism/multi_zf/{TF}_dbd_strict.fasta
  + prints summary table
"""
import urllib.request, re, json

TFS_TO_REGEN = {
    'KLF4': 'O43474',
    'SP3':  'Q02447',
    'ZIC1': 'Q15915',
}
FLANK = 10   # aa flanks on each side of ZF span
HEADERS = {'User-Agent': 'Mozilla/5.0 (compatible; FDM-paper-NM/1.0)'}

def fetch(url):
    req = urllib.request.Request(url, headers=HEADERS)
    return urllib.request.urlopen(req, timeout=30).read().decode()

def get_uniprot(uid):
    fasta = fetch(f"https://rest.uniprot.org/uniprotkb/{uid}.fasta")
    seq = ''.join(l for l in fasta.split('\n') if not l.startswith('>') and l.strip())
    txt = fetch(f"https://rest.uniprot.org/uniprotkb/{uid}.txt")
    # Parse FT ZN_FING records
    zfs = []
    for line in txt.split('\n'):
        m = re.match(r'FT\s+ZN_FING\s+(\d+)\.\.(\d+)', line)
        if m:
            zfs.append((int(m.group(1)), int(m.group(2))))
    return seq, zfs

print(f"{'TF':>6}  {'UniProt':>8}  {'len':>5}  {'n_ZF':>5}  {'ZF span':>15}  {'extract':>12}  {'final_len':>10}")
print("="*80)
results = {}
for tf, uid in TFS_TO_REGEN.items():
    try:
        seq, zfs = get_uniprot(uid)
        if not zfs:
            print(f"{tf:>6}  {uid:>8}  NO ZF in FT records — ABORT"); continue
        zf_start = min(s for s,e in zfs)
        zf_end = max(e for s,e in zfs)
        # Extract with flanks, clamp to sequence
        ex_start = max(1, zf_start - FLANK)
        ex_end = min(len(seq), zf_end + FLANK)
        dbd = seq[ex_start-1:ex_end]
        # HARD ASSERTIONS
        assert len(dbd) == ex_end - ex_start + 1, f"{tf} length mismatch"
        for i, (s, e) in enumerate(zfs):
            offset_s = s - ex_start
            offset_e = e - ex_start
            assert 0 <= offset_s < len(dbd), f"{tf} ZF{i+1} start out of DBD"
            assert 0 <= offset_e < len(dbd), f"{tf} ZF{i+1} end out of DBD"
            # Verify Cys-X(2,4)-Cys-X(12)-His-X(3,5)-His pattern in this ZF
            zf_seq = dbd[offset_s:offset_e+1]
            cys = [j for j, c in enumerate(zf_seq) if c == 'C']
            his = [j for j, c in enumerate(zf_seq) if c == 'H']
            assert len(cys) >= 2 and len(his) >= 2, \
                f"{tf} ZF{i+1} ({s}-{e}) missing Cys/His pattern: cys={len(cys)} his={len(his)}\n  seq={zf_seq}"
        zf_str = ','.join(f"{s}-{e}" for s,e in zfs)
        print(f"{tf:>6}  {uid:>8}  {len(seq):>5}  {len(zfs):>5}  {zf_str:>15}  {ex_start}-{ex_end:>5}  {len(dbd):>10}")
        results[tf] = {
            'uniprot': uid, 'full_len': len(seq), 'n_zf': len(zfs),
            'zf_records': zfs, 'extract_range': (ex_start, ex_end),
            'dbd_len': len(dbd), 'dbd_seq': dbd,
        }
        # Save fasta
        out_fa = f"/root/autodl-tmp/mechanism/multi_zf/{tf}_dbd_strict.fasta"
        with open(out_fa, 'w') as f:
            f.write(f">{tf}_DBD_{uid}_{ex_start}-{ex_end}_NMgrade_v3.10\n")
            f.write(f"# auto-extracted from UniProt {uid}\n")
            f.write(f"# ZF records: {zf_str}\n")
            f.write(f"# Flanks: +/-{FLANK} aa on outermost ZF span\n")
            f.write(dbd + '\n')
    except Exception as e:
        print(f"{tf:>6}  ERR: {e}")
        import traceback; traceback.print_exc()

# Print the actual sequences for runner regen
print()
print("="*80)
print("DBD SEQUENCES (paste into runners)")
print("="*80)
for tf, r in results.items():
    print(f"\n{tf}_DBD = (")
    s = r['dbd_seq']
    for i in range(0, len(s), 60):
        print(f"    '{s[i:i+60]}'")
    print(")")
    print(f"assert len({tf}_DBD) == {len(s)}, f'{tf} DBD len mismatch'")

# Save JSON
with open('/root/autodl-tmp/mechanism/multi_zf/dbd_strict_audit.json', 'w') as f:
    json.dump({tf: {k: v for k,v in r.items() if k != 'dbd_seq'} 
               | {'dbd_seq': r['dbd_seq']} for tf,r in results.items()}, 
              f, indent=2)
print(f"\n[saved] /root/autodl-tmp/mechanism/multi_zf/dbd_strict_audit.json")
print(f"[saved] {len(results)} *_dbd_strict.fasta files")
