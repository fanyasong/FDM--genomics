"""Figure 5: Boltz SP1 binding predictions."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# Boltz top 9 high-confidence + others
peaks = [
    ('rs574901954', 0.804, '-'),
    ('rs11590235', 0.756, 'T2D'),
    ('rs2279817', 0.753, '-'),
    ('rs55301499', 0.749, '-'),
    ('rs11868709', 0.734, '-'),
    ('rs4776345', 0.733, 'MS'),
    ('rs138864964', 0.700, "Hodgkin's"),
    ('rs498906', 0.695, '-'),
    ('rs10803410', 0.414, 'AD'),
]

names = [p[0] for p in peaks]
iptm = [p[1] for p in peaks]
disease = [p[2] for p in peaks]

# Color: red if disease, blue otherwise
colors = ['#E63946' if d != '-' else '#577590' for d in disease]

fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.barh(range(len(names)), iptm, color=colors, edgecolor='black')

ax.axvline(x=0.7, color='black', linestyle='--', linewidth=2, label='ipTM > 0.7 (high confidence)')
ax.axvline(x=0.5, color='gray', linestyle=':', linewidth=1.5, alpha=0.5, label='ipTM > 0.5 (medium)')

ax.set_yticks(range(len(names)))
labels = [f"{n}{f' ({d})' if d != '-' else ''}" for n, d in zip(names, disease)]
ax.set_yticklabels(labels, fontsize=10)
ax.invert_yaxis()
ax.set_xlabel('Boltz ipTM (SP1-DNA binding confidence)', fontsize=12)
ax.set_title('Boltz-1 predicted SP1 binding at V5 disease variants\n(9/17 ipTM > 0.7 high confidence)', 
             fontsize=12, fontweight='bold')
ax.set_xlim(0, 1.0)

for bar, val in zip(bars, iptm):
    ax.text(val + 0.01, bar.get_y() + bar.get_height()/2, f'{val:.3f}',
            va='center', fontsize=9)

import matplotlib.patches as mpatches
patches = [
    mpatches.Patch(color='#E63946', label='Disease variant'),
    mpatches.Patch(color='#577590', label='Other'),
]
ax.legend(handles=patches, loc='lower right', fontsize=10)

plt.tight_layout()
plt.savefig('/autodl-fs/data/FDM-v2/paper2/figures/fig5_boltz.png', 
            dpi=300, bbox_inches='tight')
plt.savefig('/autodl-fs/data/FDM-v2/paper2/figures/fig5_boltz.pdf', 
            bbox_inches='tight')
print("✅ Figure 5 saved")
