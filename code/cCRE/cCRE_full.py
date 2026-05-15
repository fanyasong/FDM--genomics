"""Full cCRE AUC with 1920d L3+L6+L11 concat (paper-grade)."""
import os, gzip, numpy as np, gc
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold

GENOME='/root/autodl-fs/FDM-v2/data/hg38_v2'; CCRE='/autodl-fs/data/GRCh38-cCREs.bed'
HIDDEN='/root/autodl-tmp/hidden_640d'; BIN=200

def load_yv(chrom):
    parts=[]
    with gzip.open(f'{GENOME}/{chrom}.fa.gz','rt') as f:
        for l in f:
            if not l.startswith('>'): parts.append(l.strip().upper())
    seq=''.join(parts); L=len(seq); nb=L//BIN
    sa=np.array(list(seq))
    valid=np.array([(sa[i*BIN:(i+1)*BIN]=='N').sum()/BIN<0.5 for i in range(nb)])
    mask=np.zeros(L,dtype=bool)
    with open(CCRE) as f:
        for l in f:
            p=l.strip().split('\t')
            if p[0]==chrom:
                s,e=int(p[1]),int(p[2]); mask[s:min(e,L)]=True
    y=np.array([mask[i*BIN:(i+1)*BIN].any() for i in range(nb)])
    return y,valid

def evalpair(Xt,yt,Xe,ye,name):
    np.random.seed(42)
    if len(Xt)>200000:
        idx=np.random.choice(len(Xt),200000,replace=False)
        Xt,yt=Xt[idx],yt[idx]
    clf=Pipeline([('s',StandardScaler()),('lr',LogisticRegression(C=1.0,max_iter=5000))])
    clf.fit(Xt,yt)
    pred=clf.predict_proba(Xe)[:,1]
    auc=roc_auc_score(ye,pred); ap=average_precision_score(ye,pred)
    print(f"  {name:36s} AUC={auc:.4f} AP={ap:.4f}", flush=True)
    return auc,ap

print("Loading labels..."); 
y1,v1=load_yv('chr1'); y10,v10=load_yv('chr10')
print(f"chr1: valid={v1.sum():,} cCRE+={(y1&v1).sum():,}")
print(f"chr10: valid={v10.sum():,} cCRE+={(y10&v10).sum():,}")

# 1920d concat
print("\nLoading hidden 640d files...")
H1=np.hstack([np.load(f'{HIDDEN}/chr1_L{li}_hidden_640d.npy').astype(np.float32) for li in [3,6,11]])
H10=np.hstack([np.load(f'{HIDDEN}/chr10_L{li}_hidden_640d.npy').astype(np.float32) for li in [3,6,11]])
print(f"chr1 1920d: {H1.shape}; chr10: {H10.shape}")

n1=H1.shape[0]; n10=H10.shape[0]
y1,v1=y1[:n1],v1[:n1]; y10,v10=y10[:n10],v10[:n10]

print("\n=== STRICT OOD chr10 → chr1 (L3+L6+L11 1920d) ===")
auc_10_1,_=evalpair(H10[v10],y10[v10],H1[v1],y1[v1],"L3+L6+L11 chr10→chr1")

print("\n=== STRICT OOD chr1 → chr10 ===")
auc_1_10,_=evalpair(H1[v1],y1[v1],H10[v10],y10[v10],"L3+L6+L11 chr1→chr10")

print("\n=== chr10 5-fold CV ===")
Xv=H10[v10]; yv=y10[v10]
np.random.seed(42)
if len(Xv)>200000:
    idx=np.random.choice(len(Xv),200000,replace=False)
    Xv,yv=Xv[idx],yv[idx]
kf=KFold(5,shuffle=True,random_state=42)
aucs=[]
for fi,(tr,te) in enumerate(kf.split(Xv)):
    clf=Pipeline([('s',StandardScaler()),('lr',LogisticRegression(C=1.0,max_iter=5000))])
    clf.fit(Xv[tr],yv[tr])
    pred=clf.predict_proba(Xv[te])[:,1]
    aucs.append(roc_auc_score(yv[te],pred))
    print(f"  Fold {fi+1}: AUC={aucs[-1]:.4f}")
print(f"\n  Mean: {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")
print(f"  Paper: 0.7574 ± 0.0019")

import json
json.dump({
    'strict_chr10_to_chr1': float(auc_10_1),
    'strict_chr1_to_chr10': float(auc_1_10),
    'chr10_5fold_mean': float(np.mean(aucs)),
    'chr10_5fold_std': float(np.std(aucs)),
    'paper_expected_5fold': 0.7574
}, open('/root/autodl-tmp/cCRE_full_results.json','w'), indent=2)
print("\n✓ Saved /root/autodl-tmp/cCRE_full_results.json")
