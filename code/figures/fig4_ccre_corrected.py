"""Figure 4: cCRE-corrected disease enrichment."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

groups = ['V5 ∩ cCRE', 'V5 ENCODE-novel', 'Random non-cCRE']
n_peaks = [29062, 75937, 75937]

clinvar = [5.74, 4.78, 1.03]
gwas = [4.37, 2.91, 0.76]
gt_motif = [20.35, 22.45, 1.0]

colors = ['#264653', '#2A9D8F', '#E76F51']

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# A: ClinVar
ax = axes[0]
bars = ax.bar(groups, clinvar, color=colors, edgecolor='black')
ax.set_ylabel('ClinVar pathogenic fold enrichment', fontsize=11)
ax.set_title('(A) ClinVar pathogenic\n(V5-novel = 4.78× independent)', fontsize=11, fontweight='bold')
ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5)
for bar, val in zip(bars, clinvar):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.1, f'{val:.2f}×',
            ha='center', va='bottom', fontsize=10, fontweight='bold')
ax.set_ylim(0, 7)
ax.tick_params(axis='x', rotation=20)

# B: GWAS
ax = axes[1]
bars = ax.bar(groups, gwas, color=colors, edgecolor='black')
ax.set_ylabel('GWAS catalog fold enrichment', fontsize=11)
ax.set_title('(B) GWAS catalog\n(V5-novel = 2.91× independent)', fontsize=11, fontweight='bold')
ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5)
for bar, val in zip(bars, gwas):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.1, f'{val:.2f}×',
            ha='center', va='bottom', fontsize=10, fontweight='bold')
ax.set_ylim(0, 5.5)
ax.tick_params(axis='x', rotation=20)

# C: GT motif
ax = axes[2]
bars = ax.bar(groups, gt_motif, color=colors, edgecolor='black')
ax.set_ylabel('GT-microsatellite fold enrichment', fontsize=11)
ax.set_title('(C) GT motif\n(V5-novel 22.45× > V5∩cCRE 20.35×)', fontsize=11, fontweight='bold')
ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5)
for bar, val in zip(bars, gt_motif):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.5, f'{val:.2f}×',
            ha='center', va='bottom', fontsize=10, fontweight='bold')
ax.set_ylim(0, 25)
ax.tick_params(axis='x', rotation=20)

plt.suptitle('V5 ENCODE-novel finds disease beyond cCRE annotations', 
             fontsize=13, fontweight='bold', y=1.05)
plt.tight_layout()
plt.savefig('/autodl-fs/data/FDM-v2/paper2/figures/fig4_ccre_corrected.png', 
            dpi=300, bbox_inches='tight')
plt.savefig('/autodl-fs/data/FDM-v2/paper2/figures/fig4_ccre_corrected.pdf', 
            bbox_inches='tight')
print("✅ Figure 4 saved")
