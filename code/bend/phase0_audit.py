#!/usr/bin/env python3
"""Phase 0: pre-flight audit; no GPU."""
import os, sys, json, subprocess, gzip
from pathlib import Path
from collections import defaultdict

REPORT = defaultdict(dict)
FAIL = []; WARN = []

def check(name, cond, detail="", critical=True):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}: {detail}")
    REPORT[name] = {"status": status, "detail": detail}
    if not cond:
        (FAIL if critical else WARN).append(name)

print("\n=== DISK ===")
df = subprocess.run(["df","-BG","/root/autodl-tmp","/root/autodl-fs"],
                    capture_output=True, text=True)
print(df.stdout)
for line in df.stdout.splitlines()[1:]:
    parts = line.split()
    if len(parts) >= 5:
        mount = parts[-1]
        used_pct = int(parts[-2].rstrip('%'))
        check(f"disk_{mount}", used_pct < 90,
              f"{parts[-2]} used, {parts[3]} free", critical=(used_pct >= 95))

print("\n=== BEND DATA ===")
BEND_ROOTS = ["/root/autodl-tmp/BEND_official/data",
              "/root/autodl-tmp/BEND_data/data"]
bend_root = next((r for r in BEND_ROOTS if os.path.isdir(r)), None)
check("bend_data_root", bend_root is not None, str(bend_root))

if bend_root:
    tasks = ["chromatin_accessibility","cpg_methylation","histone_modification",
             "variant_effects_disease","variant_effects_expression"]
    for t in tasks:
        tdir = os.path.join(bend_root, t)
        if not os.path.isdir(tdir):
            check(f"bend_task_{t}", False, f"missing {tdir}"); continue
        files = os.listdir(tdir)
        bed_files = [f for f in files if f.endswith(('.bed','.bed.gz','.tsv','.tsv.gz'))]
        check(f"bend_task_{t}", len(bed_files) > 0, f"{tdir}: {bed_files}")
        if bed_files:
            fpath = os.path.join(tdir, bed_files[0])
            try:
                opener = gzip.open if fpath.endswith('.gz') else open
                with opener(fpath,'rt') as f:
                    head = [next(f) for _ in range(3)]
                splits = defaultdict(int)
                with opener(fpath,'rt') as f:
                    for line in f:
                        p = line.rstrip('\n').split('\t')
                        if p: splits[p[-1]] += 1
                print(f"    {bed_files[0]} head[0]: {head[0].rstrip()[:200]}")
                print(f"    head[1]: {head[1].rstrip()[:200]}" if len(head)>1 else "")
                print(f"    split col counts: {dict(splits)}")
                REPORT[f"bend_task_{t}"]["splits"] = dict(splits)
                REPORT[f"bend_task_{t}"]["head_sample"] = head[0].rstrip()
            except Exception as e:
                print(f"    READ ERR: {e}")

print("\n=== GENOMES ===")
GENOMES = {
    "GRCh38": "/root/autodl-tmp/exp4_bend/BEND/data/genomes/GRCh38.primary_assembly.genome.fa",
    "GRCh37_nochr": "/root/autodl-tmp/exp4_bend/BEND/data/genomes/GRCh37.no-chr.fa",
}
for name in list(GENOMES.keys()):
    if not os.path.exists(GENOMES[name]):
        cands = subprocess.run(
            ["find","/root/autodl-tmp","-maxdepth","6","-name",
             f"*{'GRCh38' if name=='GRCh38' else 'GRCh37'}*.fa"],
            capture_output=True, text=True, timeout=60).stdout.split()
        if cands: GENOMES[name] = cands[0]
for name, path in GENOMES.items():
    exists = os.path.exists(path)
    sz = os.path.getsize(path)//1024**3 if exists else 0
    check(f"genome_{name}", exists, f"{path} ({sz} GB)")
    if exists and not os.path.exists(path+".fai"):
        WARN.append(f"genome_{name}_no_fai")
        print(f"    WARN: {path}.fai missing; will need 'samtools faidx {path}'")
REPORT['genome_paths'] = GENOMES

print("\n=== BEND REPO ===")
BEND_REPO_CANDS = ["/tmp/BEND_repo","/root/autodl-tmp/BEND",
                   "/root/autodl-tmp/exp4_bend/BEND"]
bend_repo = next((r for r in BEND_REPO_CANDS if os.path.isdir(r)), None)
check("bend_repo", bend_repo is not None, str(bend_repo))
if bend_repo:
    targets = ["bend/models/downstream.py","bend/io/sequtils.py","conf/supervised_tasks"]
    for t in targets:
        full = os.path.join(bend_repo, t)
        check(f"bend_file_{t}", os.path.exists(full), full)
        if t == "conf/supervised_tasks" and os.path.isdir(full):
            yamls = [f for f in os.listdir(full) if f.endswith('.yaml')]
            print(f"    yamls: {yamls}")
            for y in yamls[:5]:
                try:
                    with open(os.path.join(full,y)) as f:
                        c = f.read()
                    print(f"    --- {y} ---")
                    print('    ' + c.replace('\n','\n    ')[:600])
                except: pass
    dpy = os.path.join(bend_repo, "bend/models/downstream.py")
    if os.path.exists(dpy):
        print("    --- downstream.py (head 2500) ---")
        with open(dpy) as f:
            print('    '+f.read()[:2500].replace('\n','\n    '))
REPORT['bend_repo'] = bend_repo

print("\n=== MODELS ===")
MODELS = {
    "fdm_v311": "/root/autodl-fs/FDM_NM_v311/checkpoints/full_genome_B_v2/best_p1.pt",
    "nt500m": "/root/autodl-tmp/models_baselines/nt500m",
    "hyenadna_tiny": "/autodl-fs/data/baseline_models/hyenadna-tiny",
}
for name, path in MODELS.items():
    if os.path.exists(path):
        if os.path.isdir(path):
            sz = subprocess.run(["du","-sh",path], capture_output=True, text=True).stdout.split()[0]
            files = os.listdir(path)[:10]
            check(f"model_{name}", True, f"dir, {sz}, files={files}")
        else:
            sz = os.path.getsize(path)/1024**3
            check(f"model_{name}", True, f"file, {sz:.2f} GB")
    else:
        check(f"model_{name}", False, f"NOT FOUND: {path}")

print("\n=== FDM PROJECT TREE ===")
fdm_root = "/root/autodl-fs/FDM_NM_v311"
if os.path.isdir(fdm_root):
    for root, dirs, files in os.walk(fdm_root):
        if '__pycache__' in root or '/checkpoints' in root: continue
        depth = root.replace(fdm_root,'').count(os.sep)
        if depth > 3: continue
        py = [f for f in files if f.endswith('.py')]
        if py:
            rel = root.replace(fdm_root,'FDM_NM_v311')
            print(f"    {rel}/")
            for f in py[:25]:
                print(f"        {f}")

print("\n=== FDM CKPT KEYS ===")
ckpt_p = MODELS["fdm_v311"]
if os.path.exists(ckpt_p):
    try:
        import torch
        ck = torch.load(ckpt_p, map_location='cpu', weights_only=False)
        if isinstance(ck, dict):
            print(f"    top keys: {list(ck.keys())}")
            for k in ck.keys():
                v = ck[k]
                if isinstance(v, dict):
                    print(f"    [{k}] dict, {len(v)} keys, first 8: {list(v.keys())[:8]}")
                elif hasattr(v,'shape'):
                    print(f"    [{k}] tensor {tuple(v.shape)} {v.dtype}")
                else:
                    print(f"    [{k}] {type(v).__name__}: {str(v)[:300]}")
        else:
            print(f"    ckpt type: {type(ck)}")
    except Exception as e:
        print(f"    err loading ckpt: {e}")

print("\n=== PYTHON DEPS ===")
required = ["torch","numpy","pandas","scipy","sklearn","transformers",
            "pyfaidx","tqdm"]
import importlib
for pkg in required:
    try:
        m = importlib.import_module(pkg)
        ver = getattr(m,"__version__","?")
        check(f"py_{pkg}", True, f"v{ver}")
    except ImportError:
        check(f"py_{pkg}", False, "not installed", critical=False)

print("\n=== GPU ===")
try:
    import torch
    has = torch.cuda.is_available()
    check("cuda", has, torch.cuda.get_device_name(0) if has else "no cuda")
    if has:
        free, total = torch.cuda.mem_get_info()
        check("gpu_mem", free > 4*1024**3,
              f"{free/1024**3:.1f}/{total/1024**3:.1f} GB free")
except Exception as e:
    check("cuda", False, str(e))

print("\n=== SUMMARY ===")
print(f"FAILS: {len(FAIL)} -> {FAIL}")
print(f"WARNS: {len(WARN)} -> {WARN}")
out = "/root/autodl-tmp/bend_v4/logs/phase0_audit.json"
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out,'w') as f:
    json.dump(dict(REPORT), f, indent=2, default=str)
print(f"report -> {out}")
sys.exit(1 if FAIL else 0)
