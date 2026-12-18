# Final test comparison

Training seeds: [42, 43, 44]. Manifest: `3b9a7cebd2f37f51e76a1e941b1ce9a775e9cdbf82cf3d827ae44a243dfe56d6`.

| Configuration | Runs | Rank-1 (%) | Rank-5 (%) | mAP (%) |
|---|---:|---:|---:|---:|
| Batch-hard Triplet | 3 | 88.10 ± 1.41 | 97.64 ± 0.78 | 81.66 ± 1.13 |
| Multi-Similarity | 3 | 83.43 ± 1.51 | 97.54 ± 0.37 | 77.37 ± 1.03 |
| Proxy Anchor | 3 | 90.76 ± 2.20 | 97.99 ± 0.60 | 84.29 ± 1.43 |

Rank-k ranks identities by maximum reference-image similarity. AP ranks gallery images; mAP averages queries within each identity, then averages identities.
± denotes sample SD across training seeds, not a confidence interval over animals or datasets. Three seeds do not establish statistical significance.
These are results under one fixed custom identity split, not official competition test scores or evidence of unknown-identity rejection.
Native training loss magnitudes differ across objectives. Timing is observed, includes variable early-stopping budgets, and may be affected by system load.
Gallery/query capture-session independence remains as documented in protocol_notes.json. dHash screening alone cannot verify independence.
Do not change hyperparameters or gallery/query choices using these final test results. Report negative/equal outcomes honestly.