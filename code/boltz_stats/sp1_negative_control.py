"""
SP1 d=-0.77 reviewer-proof:
  - shuffle case/control labels 1000 times → null distribution
  - confirm true d is in extreme tail
  - test ALSO: shuffle the V5_score (which defines cases) and re-pick top-30
"""
import json, numpy as np
from scipy import stats
from pathlib import Path

with open('/root/autodl-tmp/mechanism/dipTM_physical_metrics_SP1.json') as f:
    data = json.load(f)

# Use absolute delta_iptm as the test statistic
# Each variant has v5_score (which selected cases) + delta_iptm (Boltz output)
cases  = [d for d in data if d['group']=='case']
ctrls  = [d for d in data if d['group']=='control']
case_d = np.array([abs(d['delta_iptm']) for d in cases])
ctrl_d = np.array([abs(d['delta_iptm']) for d in ctrls])
all_d  = np.concatenate([case_d, ctrl_d])
n_case = len(case_d)

obs_d = (case_d.mean() - ctrl_d.mean()) / np.sqrt((case_d.var(ddof=1)+ctrl_d.var(ddof=1))/2)
print(f"Observed Cohen's d (|Δiptm|, cases vs ctrls): {obs_d:+.4f}")

# Permutation null (label shuffle)
np.random.seed(42)
null_ds = []
for _ in range(10000):
    perm = np.random.permutation(all_d)
    a, b = perm[:n_case], perm[n_case:]
    null_ds.append((a.mean()-b.mean()) / np.sqrt((a.var(ddof=1)+b.var(ddof=1))/2))
null_ds = np.array(null_ds)

p_perm = (np.abs(null_ds) >= abs(obs_d)).mean()
print(f"\nPermutation p (10K shuffles, |d|): {p_perm:.4e}")
print(f"  null d 95% range: [{np.percentile(null_ds,2.5):+.3f}, {np.percentile(null_ds,97.5):+.3f}]")
print(f"  observed d outside null: {'YES ✓' if p_perm < 0.05 else 'NO ✗'}")

# Save
with open('/root/autodl-tmp/bend_v4/results/sp1_permutation.json','w') as f:
    json.dump({'obs_d': float(obs_d), 'p_perm_10k': float(p_perm),
               'null_d_p2.5': float(np.percentile(null_ds,2.5)),
               'null_d_p97.5': float(np.percentile(null_ds,97.5))}, f, indent=2)
print("\n[saved] sp1_permutation.json")
