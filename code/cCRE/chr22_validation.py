import gzip, numpy as np, json
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold

GENOME='/root/autodl-fs/FDM-v2/data/hg38_v2'
CCRE='/autodl-fs/data/GRCh38-cCREs.bed'
HIDDEN='/root/autodl-tmp/hidden_640d'
BIN=200

# Load chr22
parts=[]
with gzip.open(f'{GENOME}/chr22.fa.gz','rt') as f:
    for l in f:
        if not l.startswith('>'): parts.append(l.strip().upper())
seq=''.join(parts); L=len(seq); nb=L//BIN
sa=np.array(list(seq))
valid=np.array([(sa[i*BIN:(i+1)*BIN]=='N').sum()/BIN<0.5 for i in range(nb)])
mask=np.zeros(L,dtype=bool)
with open(CCRE) as f:
    for l in f:
        p=l.strip().split('\t')
        if p[0]=='chr22':
            s,e=int(p[1]),int(p[2]); mask[s:min(e,L)]=True
y=np.array([mask[i*BIN:(i+1)*BIN].any() for i in range(nb)])
print(f"chr22: nb={nb:,} valid={valid.sum():,} cCRE+={(y&valid).sum():,}")

# Load chr22 1920d hidden
H=np.hstack([np.load(f'{HIDDEN}/chr22_L{li}_hidden_640d.npy').astype(np.float32) for li in [3,6,11]])
H=H[:nb]
print(f"chr22 1920d: {H.shape}")

# 5-fold CV (chr22 is training chrom for V5-Large, so this is in-distribution)
Xv=H[valid]; yv=y[valid]
np.random.seed(42)
if len(Xv)>200000:
    idx=np.random.choice(len(Xv),200000,replace=False); Xv,yv=Xv[idx],yv[idx]
kf=KFold(5,shuffle=True,random_state=42)
aucs=[]
for fi,(tr,te) in enumerate(kf.split(Xv)):
    clf=Pipeline([('s',StandardScaler()),('lr',LogisticRegression(C=1.0,max_iter=5000))])
    clf.fit(Xv[tr],yv[tr])
    pred=clf.predict_proba(Xv[te])[:,1]
    aucs.append(roc_auc_score(yv[te],pred))
    print(f"  Fold {fi+1}: AUC={aucs[-1]:.4f}")

print(f"\nchr22 (TRAINING) 5-fold CV: AUC = {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")
print(f"Note: chr22 is V5-Large training chrom; expected to be inflated vs OOD")
print(f"chr10 OOD CV (paper):     AUC = 0.7566 ± 0.0017")
print(f"chr10→chr1 strict OOD:    AUC = 0.7522")

json.dump({
    'chr22_5fold_mean': float(np.mean(aucs)),
    'chr22_5fold_std': float(np.std(aucs)),
    'chr10_OOD_paper': 0.7566,
    'chr10_to_chr1_strict': 0.7522,
    'note': 'chr22 is V5-Large training chrom; AUC may be inflated. Compare to chr10 OOD.'
},open('/root/autodl-tmp/chr22_validation.json','w'),indent=2)
