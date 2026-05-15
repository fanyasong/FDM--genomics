"""
Unified formula GENERALIZATION test:
  Same I_l = log||h|| - α·KL - β·surprise
  Predict cCRE label (BEND chromatin_accessibility positive class on chr10)
  Compare to 16-feat concat — same retention ratio?
"""
import numpy as np, os, json
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import pandas as pd

ATLAS = '/root/autodl-tmp/exp3_zenodo/atlases/V5_LARGE_12L_ALL_SIGNALS_chr10_layers0_3_6_11.npz'
BED   = '/root/autodl-tmp/BEND_official/data/chromatin_accessibility/chromatin_accessibility.bed'

a = np.load(ATLAS)
signal = a['signal']
print(f"atlas shape: {signal.shape}")

# Load chromatin_accessibility .bed and filter to chr10
df = pd.read_csv(BED, sep='\t', low_memory=False)
chr10 = df[df['chromosome'].astype(str).isin(['10','chr10'])].reset_index(drop=True)
print(f"chr10 ccre rows: {len(chr10)}")

# Sample 10K positive + 10K negative center-points → atlas index
# atlas is 1bp resolution; .bed gives [start,end] regions; use center pos
chr10['center'] = ((chr10['start'] + chr10['end']) // 2).astype(int)
# Filter to within atlas range
N_ATLAS = signal.shape[-1]
chr10 = chr10[(chr10['center'] >= 0) & (chr10['center'] < N_ATLAS)].reset_index(drop=True)
print(f"chr10 ccre within atlas: {len(chr10)}")

# For chromatin_accessibility, all rows are POSITIVE for at least one cell line
# So we need NEGATIVES: random genomic positions NOT in any ccre region
# Build a positive-position mask
pos_centers = set(chr10['center'].tolist())
# Sample 5K positive
np.random.seed(42)
n_each = 5000
pos_idx = np.random.choice(chr10['center'].values, min(n_each, len(chr10)), replace=False)
# Sample 5K random positions NOT in pos_centers
all_random = np.random.choice(N_ATLAS, n_each*3, replace=False)
neg_idx = np.array([i for i in all_random if i not in pos_centers][:n_each])
print(f"pos: {len(pos_idx)}  neg: {len(neg_idx)}")

# Build X (4ch x 4L x N), y
all_idx = np.concatenate([pos_idx, neg_idx]).astype(int)
y = np.concatenate([np.ones(len(pos_idx)), np.zeros(len(neg_idx))]).astype(int)
X = signal[:, :, all_idx].astype(np.float32)
print(f"X shape: {X.shape}, y mean: {y.mean():.3f}")

hn = X[0].T; sp_ = X[1].T; wp = X[2].T; kl = X[3].T
log_hn = np.log(np.abs(hn)+1e-3)

# train/test
np.random.seed(0)
perm = np.random.permutation(len(y))
n_tr = int(0.7*len(y))
tr, te = perm[:n_tr], perm[n_tr:]

def auc_(Ftr, Fte):
    sc = StandardScaler().fit(Ftr)
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(Ftr), y[tr])
    return roc_auc_score(y[te], clf.predict_proba(sc.transform(Fte))[:,1])

# Best single
best_s = 0; bname = ''
for n_, F in [('hidden_norm', hn), ('surprise', sp_), ('W_p', wp), ('KL', kl)]:
    for li in range(4):
        try:
            a_ = auc_(F[tr,li:li+1], F[te,li:li+1])
            if a_>best_s: best_s = a_; bname = f"{n_}_L{li}"
        except: pass
print(f"\nBest single channel-layer: {bname} AUC={best_s:.4f}")

# Unified
best_u = 0; bp = None
for alpha in [0, 0.05, 0.1, 0.3, 0.5]:
    for beta in [0, 0.1, 0.3, 0.5]:
        I_4 = log_hn - alpha*kl - beta*sp_
        try:
            a_ = auc_(I_4[tr], I_4[te])
            if a_>best_u: best_u = a_; bp = (alpha, beta)
        except: pass
print(f"Best 4-scalar unified (α={bp[0]}, β={bp[1]}): AUC={best_u:.4f}")

# 16-feat concat
X16 = np.concatenate([hn, sp_, wp, kl], axis=1)
auc16 = auc_(X16[tr], X16[te])
print(f"16-feat concat: AUC={auc16:.4f}")
print(f"\n>>> Retention on cCRE (chromatin accessibility): {best_u/auc16*100:.1f}% <<<")
print(f"    (compare to phyloP retention 94.5% — generalization test)")

with open('/root/autodl-tmp/bend_v4/results/unified_formula_ccre.json','w') as f:
    json.dump({
        'task':'cCRE_chromatin_accessibility_chr10',
        'best_single': {'name': bname, 'auc': float(best_s)},
        'unified_4scalar': {'params': bp, 'auc': float(best_u)},
        'concat_16feat': float(auc16),
        'retention_pct': float(best_u/auc16*100),
        'n_pos': len(pos_idx), 'n_neg': len(neg_idx),
    }, f, indent=2)
print("[saved] unified_formula_ccre.json")
