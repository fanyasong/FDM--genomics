"""Figure 3: Cross-species GT-microsatellite enrichment."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

species_data = [
    ('hg38', 21.87, 'Mammal', 0),
    ('panTro6', 23.19, 'Mammal', 6.4),
    ('mm39', 22.07, 'Mammal', 87.8),
    ('oryCun2', 20.50, 'Mammal', 87.8),
    ('bosTau9', 19.69, 'Mammal', 96.0),
    ('susScr11', 19.39, 'Mammal', 96.0),
    ('canFam6', 17.77, 'Mammal', 96.0),
    ('galGal6', 14.66, 'Bird', 318.9),
    ('anoCar2', 10.90, 'Reptile', 318.9),
    ('xenTro10', 16.55, 'Amphibian', 351.8),
    ('danRer11', 20.81, 'Fish', 435.2),
    ('dm6', 12.21, 'Fly', 750),
    ('ce11', 3.10, 'Worm', 750),
    ('sacCer3', 2.18, 'Yeast', 1500),
]

names = [s[0] for s in species_data]
gts = [s[1] for s in species_data]
lineages = [s[2] for s in species_data]
mya = [s[3] for s in species_data]

color_map = {
    'Mammal': '#E63946', 'Bird': '#F9C74F', 'Reptile': '#90BE6D',
    'Amphibian': '#43AA8B', 'Fish': '#577590', 'Fly': '#9D4EDD',
    'Worm': '#777777', 'Yeast': '#444444',
}
colors = [color_map[l] for l in lineages]

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Panel A
ax = axes[0]
bars = ax.bar(range(len(names)), gts, color=colors, edgecolor='black', linewidth=0.5)
ax.axhline(y=10, color='red', linestyle='--', linewidth=1.5, alpha=0.6, label='10× threshold')
ax.axhline(y=5, color='orange', linestyle=':', linewidth=1.2, alpha=0.5, label='5× threshold')
ax.set_xticks(range(len(names)))
ax.set_xticklabels(names, rotation=45, ha='right', fontsize=10)
ax.set_ylabel('GT-microsatellite fold enrichment', fontsize=12)
ax.set_title('(A) GT-microsatellite enrichment (V5 atlas, 14 species)', 
             fontsize=12, fontweight='bold')
ax.set_ylim(0, 26)

for bar, gt in zip(bars, gts):
    ax.text(bar.get_x() + bar.get_width()/2, gt + 0.4, f'{gt:.1f}',
            ha='center', va='bottom', fontsize=8)

patches = [mpatches.Patch(color=color_map[l], label=l) 
           for l in ['Mammal', 'Bird', 'Reptile', 'Amphibian', 'Fish', 'Fly', 'Worm', 'Yeast']]
ax.legend(handles=patches, loc='upper right', fontsize=8, ncol=2, frameon=False)

# Panel B
ax = axes[1]
for sp, gt, ln, m in species_data:
    ax.scatter(max(m, 0.5), gt, s=200, c=color_map[ln], 
               edgecolor='black', linewidth=1.5, alpha=0.8, zorder=3)
    ax.annotate(sp, (max(m, 0.5), gt), xytext=(7, 5), 
                textcoords='offset points', fontsize=8)

ax.axhline(y=10, color='red', linestyle='--', linewidth=1.5, alpha=0.6, label='10× threshold')
ax.axvline(x=525, color='red', linestyle=':', linewidth=2, alpha=0.5, label='Vertebrate radiation (525 MYA)')
ax.axvline(x=750, color='purple', linestyle=':', linewidth=2, alpha=0.5, label='Bilaterian (~750 MYA)')

ax.set_xlabel('Divergence time from human (MYA, log scale)', fontsize=12)
ax.set_ylabel('GT fold enrichment', fontsize=12)
ax.set_title('(B) GT enrichment vs evolutionary distance', fontsize=12, fontweight='bold')
ax.set_xscale('log')
ax.set_xlim(0.3, 2500)
ax.set_ylim(0, 26)
ax.legend(loc='upper right', fontsize=9, frameon=False)
ax.grid(True, alpha=0.3, zorder=0)

plt.tight_layout()
plt.savefig('/autodl-fs/data/FDM-v2/paper2/figures/fig3_cross_species.png', 
            dpi=300, bbox_inches='tight')
plt.savefig('/autodl-fs/data/FDM-v2/paper2/figures/fig3_cross_species.pdf', 
            bbox_inches='tight')
print("✅ Figure 3 saved")
