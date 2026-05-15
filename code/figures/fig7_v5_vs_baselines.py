"""Figure 7: V5 vs Baselines GT motif fold."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

methods = ['V5\n(ours)', 'V5 shuffled\n(positional ctrl)', 
           'GC-rich top\n(supervised proxy)', 'Random\nregions']
gt_folds = [24.57, 2.93, 1.5, 1.0]
colors = ['#E63946', '#F4A261', '#577590', '#777777']

fig, ax = plt.subplots(figsize=(8, 6))
bars = ax.bar(methods, gt_folds, color=colors, edgecolor='black', linewidth=0.5)

ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5, label='No enrichment (1×)')
ax.set_ylabel('GT-microsatellite fold enrichment', fontsize=12)
ax.set_title('V5 vs baseline methods — GT motif at top peaks\n(V5 8-15× higher than any control)', 
             fontsize=12, fontweight='bold')
ax.set_ylim(0, 28)

for bar, val in zip(bars, gt_folds):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.4, f'{val:.2f}×',
            ha='center', va='bottom', fontsize=11, fontweight='bold')

# Annotate ratio
ax.annotate('', xy=(0.05, 24.57), xytext=(0.05, 2.93),
            arrowprops=dict(arrowstyle='<->', color='red', lw=1.5))
ax.text(0.45, 14, '8.45× ratio\n(positional)', fontsize=10, color='red',
        fontweight='bold')

ax.legend(loc='upper right', fontsize=10)
plt.tight_layout()
plt.savefig('/autodl-fs/data/FDM-v2/paper2/figures/fig7_v5_vs_baselines.png',
            dpi=300, bbox_inches='tight')
plt.savefig('/autodl-fs/data/FDM-v2/paper2/figures/fig7_v5_vs_baselines.pdf',
            bbox_inches='tight')
print("✅ Figure 7 saved")
