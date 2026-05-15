import sys, os, gzip, time
if '/root/autodl-fs/FDM-v2/code/FDM-v2' not in sys.path:
    sys.path.insert(0, '/root/autodl-fs/FDM-v2/code/FDM-v2')
import torch, numpy as np, inspect
from fdm.model import FDM_Entropy_LM

CKPT='/root/autodl-fs/FDM-v2/checkpoints/v5_large_v4r_step100k_FINAL.pt'
GENOME='/root/autodl-fs/FDM-v2/data/hg38_v2'
OUT='/root/autodl-tmp/hidden_640d'
os.makedirs(OUT, exist_ok=True)

c=torch.load(CKPT,map_location='cpu',weights_only=False)
sig=inspect.signature(FDM_Entropy_LM.__init__)
cfg_m=c['config']['model']
kw={'d_model':cfg_m['d'],'n_layers':cfg_m['n_layers'],'vocab_size':cfg_m['vocab_size'],
    'p_scales_list':cfg_m['p_scales'],'win_sizes_list':cfg_m['lw_sizes'],'k_vals_list':cfg_m['k_sizes']}
for p,po in sig.parameters.items():
    if p in kw or p in ['self','horizons']: continue
    if isinstance(po.default,bool): kw[p]=False
m=FDM_Entropy_LM(**kw).cuda().eval()
m.load_state_dict(c['model_state'],strict=False)

WIN=4096; BIN=200
TOK={'A':0,'T':1,'G':2,'C':3,'N':4}
parts=[]
with gzip.open(f'{GENOME}/chr22.fa.gz','rt') as f:
    for l in f:
        if not l.startswith('>'): parts.append(l.strip().upper())
seq=''.join(parts); L=len(seq); nb=L//BIN
print(f"chr22: L={L:,} nb={nb:,}")

LAYERS=[3,6,11]
outs={li:np.zeros((nb,640),dtype=np.float16) for li in LAYERS}
captured={}
hooks=[]
for li in LAYERS:
    def mk(lid):
        def h(mod,a,o):
            captured[lid]=o[0] if isinstance(o,tuple) else o
        return h
    hooks.append(m.layers[li].register_forward_hook(mk(li)))

BATCH=4
n_win=(L-WIN)//WIN+1
t0=time.time()
with torch.no_grad():
    for bs in range(0,n_win,BATCH):
        seqs=[]; starts=[]
        for i in range(bs,min(bs+BATCH,n_win)):
            s=i*WIN
            if s+WIN>L: break
            ids=[TOK.get(b,4) for b in seq[s:s+WIN]]
            ids=ids+[5]*(WIN-len(ids))
            seqs.append(ids); starts.append(s)
        if not seqs: break
        tk=torch.tensor(seqs,dtype=torch.long,device='cuda')
        _=m(tk)
        for li in LAYERS:
            h=captured[li]
            for j,ws in enumerate(starts):
                hs=h[j].cpu().float().numpy()
                bsi=ws//BIN
                for k in range(WIN//BIN):
                    bi=bsi+k
                    if bi>=nb: break
                    outs[li][bi]=hs[k*BIN:(k+1)*BIN].mean(axis=0).astype(np.float16)
        if bs%(BATCH*100)==0:
            print(f"  {bs}/{n_win} ETA={(time.time()-t0)/max(bs+BATCH,1)*(n_win-bs-BATCH)/60:.1f}min",flush=True)
for h in hooks: h.remove()
for li in LAYERS:
    np.save(f'{OUT}/chr22_L{li}_hidden_640d.npy',outs[li])
    print(f"  saved chr22_L{li}: {outs[li].nbytes/1e9:.2f}GB")
print("✓ chr22 done")
