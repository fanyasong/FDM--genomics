# FDM-genomics

Reproducibility code for: "A 4-scalar lens decodes genomic foundation-model representations through emergent bimodal sparsity" (Fan & Fan, 2026; submitted to Nature Machine Intelligence).

Companion data deposit: Zenodo DOI 10.5281/zenodo.XXXXXX (activated on acceptance).

## Structure
- code/model/         FDM wave-cache architecture (V5-Large 30M, v3.11 88M)
- code/atlas/         Hidden-state atlas extraction
- code/compression/   4-scalar evidence-accumulation formula
- code/bimodal/       Bimodal sparsity + cross-architecture overlap
- code/cCRE/          ENCODE cCRE classification + leakage controls
- code/bend/          BEND benchmark + multi-channel ablation
- code/boltz/         8-TF Boltz pipeline (runners, DBD audit, physical anchoring)
- code/boltz_stats/   Stouffer meta, permutation, Cohen's d, regression
- code/cross_ancestry/  gnomAD 8-population stability
- code/gt_microsat/   23-species GT enrichment
- code/hidra/         HiDRA reporter correlation
- code/clinvar/       ClinVar variant evaluation
- code/probing/       Layer-resolved probing
- code/figures/       Figure generation
- results_reference/  Known-good output JSONs

## Hardware
NVIDIA RTX 5090 (CUDA 12.x). Boltz ~22 GPU-hr; V5-Large pretraining ~80 GPU-hr; v3.11 ~250 GPU-hr.

## License
MIT.

## Citation
Fan Y. & Fan Y. (2026). A 4-scalar lens decodes genomic foundation-model representations through emergent bimodal sparsity. Submitted to Nature Machine Intelligence.
