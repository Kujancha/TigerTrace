# Final test comparison

Training seeds: [42, 43, 44]. Manifest: `1d36829fb97818c2d29642d3f06bcad6ae5dace786082677d2d00c1e39a4aeb0`.

| Configuration | Runs | Rank-1 (%) | Rank-5 (%) | mAP (%) |
|---|---:|---:|---:|---:|
| Batch-hard Triplet | 3 | 91.34 ± 1.20 | 98.32 ± 0.68 | 85.07 ± 1.92 |
| Multi-Similarity | 3 | 91.79 ± 0.83 | 97.98 ± 0.35 | 85.41 ± 1.58 |
| Proxy Anchor | 3 | 91.90 ± 0.66 | 97.73 ± 0.48 | 84.83 ± 1.39 |
| Pretrained features (768D) | 1 extractor | 93.38 | 97.50 | 86.13 |

Rank-k ranks identities by maximum reference-image similarity. AP ranks gallery images; mAP averages queries within each identity, then averages identities.
± denotes sample SD across training seeds, not a confidence interval over animals or datasets. Three seeds do not establish statistical significance.
These are results under one fixed custom identity split, not official competition test scores or evidence of unknown-identity rejection.
Native training loss magnitudes differ across objectives. Timing is observed, includes variable early-stopping budgets, and may be affected by system load.
Pretrained features have 768 dimensions; trained embeddings have 128. This is a representation baseline, not a matched-dimension ablation.
Gallery/query capture-session independence remains as documented in protocol_notes.json. dHash screening alone cannot verify independence.
Do not change hyperparameters or gallery/query choices using these final test results. Report negative/equal outcomes honestly.