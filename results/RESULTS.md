# TigerTrace: final results

This document reports the final results of the TigerTrace study: Amur tiger re-identification by image retrieval with a ViT-Base backbone, comparing three metric-learning losses (Batch-hard Triplet, Multi-Similarity, Proxy Anchor). It covers how the final configuration was chosen, its test results, how it compares with the initial configuration, and what the errors look like.

All figures are in [`figures/`](figures/) and are produced by `python analysis/final_figures.py`. The script reads `results/experiments/` (follow-up run) and `results_old/evaluation/` (first run). The bootstrap intervals are also saved in [`figures/stats.json`](figures/stats.json).

---

## 1. Setup in brief

| | |
|---|---|
| Data | ATRW re-identification training set: 1,877 images of 107 annotation identities after removing exact duplicates |
| Split (fixed, identity-disjoint, seed 42) | Train: 60 tigers, 1,136 images. Validation: 14 tigers, 28 gallery images and 211 queries. Test: 33 tigers, 66 gallery images and 436 queries |
| Gallery | 2 reference images per tiger; every other image of that tiger is a query |
| Backbone | `vit_base_patch16_224.augreg_in21k_ft_in1k` (ImageNet-21k pretrained, ImageNet-1k fine-tuned) |
| Embedding | Head: Linear(768→256), ReLU, Linear(256→128), then L2-normalised. Output is a 128-D unit vector |
| Training | Adam, 4 tigers × 2 images per batch, 142 steps per epoch, at most 30 epochs, early stopping after 8 epochs without improvement, checkpoint chosen by best validation mAP |
| Seeds | 42, 43, 44 for every configuration. For a given seed, all losses start from identical weights |
| Metrics | Rank-1, Rank-5 (identity ranked by its best-matching reference image) and mAP over gallery images, all macro-averaged (each tiger counts equally) |
| Hardware | Kaggle, one Tesla T4 |

**Reading the numbers.** "±" is the sample standard deviation across the 3 training seeds. It is not a confidence interval. Bootstrap intervals over test tigers are given separately in §4.

---

## 2. Choosing the final configuration (validation only)

The initial configuration fine-tuned the last 4 ViT blocks at learning rate 1e-4. Its runs overfitted almost immediately: four of nine had their best validation score after epoch 1. Three alternatives were then tried, changing one thing at a time. The selection rule was fixed before running: **the highest validation mAP averaged over the three losses wins, and only the winner is evaluated on the test set.**

![Configuration selection](figures/fig01_configuration_selection.png)

**Figure 1.** Validation mAP of the four training configurations for each loss, evaluated on the 14 validation tigers. Filled markers show the mean over three training seeds (42, 43, 44), whiskers the sample standard deviation, and open markers the individual seeds. The dashed line in each group is the mean over the three losses, which was the pre-registered selection criterion; the dotted line is the validation mAP of the untrained embedding head (83.9%). The head-only configuration (shaded) was selected. The y-axis does not start at zero.

| Configuration | What changed | Triplet | Multi-Similarity | Proxy Anchor | **Mean** |
|---|---|---:|---:|---:|---:|
| Initial | last 4 blocks trained, lr 1e-4 | 85.6 ± 1.4 | 85.8 ± 1.0 | 84.2 ± 0.2 | 85.2 |
| Larger batch | 8 tigers × 4 images per batch | 86.3 ± 2.8 | 85.0 ± 1.5 | 84.8 ± 1.3 | 85.4 |
| Lower learning rate | lr 1e-5 | 90.1 ± 1.0 | 88.5 ± 0.8 | 86.6 ± 1.1 | 88.4 |
| **Head only** | **backbone frozen** | **90.9 ± 1.4** | **89.8 ± 1.2** | **89.5 ± 0.4** | **90.1** |

Validation mAP (%), mean ± SD over 3 seeds.

**Head only won**, so it is the final configuration. The ranking tells a consistent story: **the less the backbone changes, the better.** Freezing it scored best, a ten times smaller learning rate came second, and changing the batch composition made almost no difference. With 60 training tigers, updating 28.6 M backbone parameters (the last 4 blocks) overfits; the pretrained features are already good, and training only the small head keeps them intact.

---

## 3. Final test results (head only)

![Final test results](figures/fig02_test_results.png)

**Figure 2.** Test-set performance of the final (head-only) configuration on 33 unseen tigers (436 queries, 66 gallery images): (a) Rank-1, (b) Rank-5 and (c) mAP, macro-averaged over tigers. Filled markers and labels give the mean over three training seeds, whiskers the sample standard deviation, and open markers the individual seeds. The y-axes are truncated to make the seed variation visible.

| Loss | Rank-1 (%) | Rank-5 (%) | mAP (%) |
|---|---:|---:|---:|
| Batch-hard Triplet | 91.34 ± 1.20 | **98.32 ± 0.68** | 85.07 ± 1.92 |
| Multi-Similarity | 91.79 ± 0.83 | 97.98 ± 0.35 | **85.41 ± 1.58** |
| Proxy Anchor | **91.90 ± 0.66** | 97.73 ± 0.48 | 84.83 ± 1.39 |

**Per run**

| Loss | Seed | Best epoch / epochs run | Val mAP | Test Rank-1 | Test Rank-5 | Test mAP | Train time (s) |
|---|---|---|---:|---:|---:|---:|---:|
| Triplet | 42 | 9 / 17 | 89.46 | 92.43 | 98.91 | 85.57 | 260 |
| Triplet | 43 | 15 / 23 | 92.34 | 90.05 | 97.57 | 82.96 | 358 |
| Triplet | 44 | 7 / 15 | 90.95 | 91.53 | 98.48 | 86.70 | 230 |
| Multi-Similarity | 42 | 11 / 19 | 89.70 | 92.20 | 97.89 | 86.40 | 284 |
| Multi-Similarity | 43 | 8 / 16 | 90.96 | 90.83 | 97.69 | 83.59 | 244 |
| Multi-Similarity | 44 | 2 / 10 | 88.65 | 92.33 | 98.37 | 86.24 | 150 |
| Proxy Anchor | 42 | 3 / 11 | 89.08 | 92.41 | 97.93 | 85.99 | 167 |
| Proxy Anchor | 43 | 2 / 10 | 89.79 | 91.15 | 97.19 | 83.28 | 154 |
| Proxy Anchor | 44 | 3 / 11 | 89.54 | 92.15 | 98.08 | 85.21 | 170 |

Seed 43 gave the lowest test mAP for all three losses, while Triplet seed 43 had the highest validation score of any run. A good validation score on 14 tigers did not predict a good test score.

![CMC curves](figures/fig03_cmc.png)

**Figure 3.** Cumulative matching characteristic (CMC) curves of the final configuration on the test set, showing the fraction of queries whose correct tiger appears among the top *k* ranked identities. Lines are means over three seeds; shaded bands are ±1 standard deviation. The y-axis is truncated.

---

## 4. Do the losses differ? No, not measurably.

The three losses are within 0.6 Rank-1 points and 0.6 mAP points of each other. That is smaller than the variation between seeds (SD 0.7–1.9). To check this on the test tigers themselves, each pair of losses was compared tiger by tiger (seed-averaged per-tiger scores), with 95% bootstrap intervals over the 33 test tigers (20,000 resamples).

![Paired differences between losses](figures/fig04_loss_differences.png)

**Figure 4.** Pairwise differences between losses in (a) Rank-1 and (b) mAP on the test set, in percentage points (pp). Points are mean paired differences of seed-averaged per-tiger scores; horizontal lines are 95% bootstrap confidence intervals over the 33 test tigers (20,000 resamples). All intervals include zero. This analysis was carried out after the test results were known and should be read as exploratory.

| Comparison | Rank-1 difference | mAP difference |
|---|---|---|
| Proxy Anchor − Triplet | +0.57 [−1.60, +2.92] | −0.25 [−2.06, +1.81] |
| Multi-Similarity − Triplet | +0.45 [−0.45, +1.40] | +0.33 [−0.97, +1.80] |
| Proxy Anchor − Multi-Similarity | +0.12 [−2.08, +2.50] | −0.58 [−2.40, +1.53] |

**With a frozen backbone, the choice of loss does not measurably matter.** The intervals rule out differences larger than about 2–3 points. Note that this analysis was done after the test results were seen, and it covers tiger-to-tiger variation only, with the three seeds held fixed.

---

## 5. Comparison with the initial configuration

The same split, seeds and code were used for both, so the comparison is paired.

![Initial vs final](figures/fig05_initial_vs_final.png)

**Figure 5.** Test (a) Rank-1 and (b) mAP of the initial configuration (last four ViT blocks fine-tuned; open markers) and the final head-only configuration (frozen backbone; filled markers), using the same split and seeds. Whiskers show the sample standard deviation over three seeds; numbers give the change in the mean in percentage points.

| Loss | Rank-1: initial → head only | mAP: initial → head only | Rank-1 change, 95% bootstrap interval |
|---|---|---|---|
| Triplet | 88.10 → 91.34 | 81.66 → 85.07 | +3.23 [+1.01, +5.69] |
| Multi-Similarity | 83.43 → 91.79 | 77.37 → 85.41 | **+8.36 [+5.07, +11.89]** |
| Proxy Anchor | 90.76 → 91.90 | 84.29 → 84.83 | +1.14 [−0.89, +3.13] |

Freezing the backbone **clearly helped Triplet and Multi-Similarity**; for Proxy Anchor the gain was small and within noise. In the initial configuration the losses did differ: Proxy Anchor led Multi-Similarity by 7.3 Rank-1 points. That difference came from **how much each loss damaged the pretrained features while fine-tuning.** Once the backbone is frozen there is nothing to damage, and the three losses end up in the same place.

---

## 6. Training behaviour

![Validation curves](figures/fig06_validation_curves.png)

**Figure 6.** Validation mAP per epoch during head-only training for (a) Batch-hard Triplet, (b) Multi-Similarity and (c) Proxy Anchor. Epoch 0 is the untrained head. Line style distinguishes seeds; stars mark the checkpoint selected by validation mAP. Training stopped after eight epochs without improvement.

- **All runs improve quickly from the untrained head** (validation mAP 83–85% at epoch 0), gaining 4–6 points within 1–2 epochs.
- **Proxy Anchor converges fastest and most consistently:** best epoch 2–3 in every seed, and the shortest training (164 s on average, against 226 s for Multi-Similarity and 283 s for Triplet).
- **Triplet and Multi-Similarity keep improving for longer** (best epochs 2–15) but fluctuate more from epoch to epoch.

![Training loss](figures/fig07_training_loss.png)

**Figure 7.** Training loss per epoch during head-only training for (a) Batch-hard Triplet, (b) Multi-Similarity and (c) Proxy Anchor. Each objective has its own scale, so magnitudes are not comparable across panels.

**Cost.** Freezing the backbone halved peak GPU memory (0.45 GB, against 0.94 GB in the initial configuration) and made each batch about 11% faster (0.108 s against 0.122 s). Total training time for all nine runs was 34 minutes, similar to the initial configuration's 31 minutes, because the head-only runs trained for more epochs before stopping. Embedding the 502 test images takes about 9 seconds.

---

## 7. How the embeddings are shaped

![Similarity distributions](figures/fig08_similarity_distributions.png)

**Figure 8.** Distributions of cosine similarity between test queries and gallery images for (a) Batch-hard Triplet, (b) Multi-Similarity and (c) Proxy Anchor (head-only, seed 42). Coloured histograms show same-tiger pairs and grey histograms different-tiger pairs; dashed lines mark the means. Densities are normalised per histogram.

| Loss | Mean similarity, same tiger | Mean similarity, different tiger | Gap |
|---|---:|---:|---:|
| Triplet | 0.74 | 0.09 | 0.65 |
| Multi-Similarity | 0.69 | 0.20 | 0.49 |
| Proxy Anchor | 0.89 | 0.68 | 0.21 |

The losses produce very differently shaped embedding spaces. **The pair-based losses (Triplet, Multi-Similarity) spread tigers across the sphere,** with different tigers close to orthogonal. **Proxy Anchor packs every tiger into a narrow cone,** with high similarity even between different tigers. Yet retrieval accuracy is the same, because identification depends only on which gallery image ranks *highest*, not on the absolute similarity. One practical consequence: **a fixed "is this a known tiger?" threshold would have to be set separately for each loss.** The demo therefore uses a different default for each loss; these were set on the test tigers and are not calibrated.

---

## 8. Where the errors are

![Per-tiger Rank-1](figures/fig09_per_identity.png)

**Figure 9.** Rank-1 accuracy of each test tiger under the final configuration, averaged over three seeds. Tigers (ATRW identity IDs) are ordered from hardest to easiest by their mean over the three losses; cells without a number are 100%. The colour scale starts at 40%.

- **Errors are concentrated in a few tigers.** 11 of the 33 test tigers are identified correctly in every query of all 9 runs. The five hardest (IDs 271, 268, 76, 69, 244) average 57–71% Rank-1.
- **The same confusions recur across losses and seeds.** Of 385 failed queries across all 9 runs, the most common are 268 predicted as 271 (63), 244 as 249 (30), and 66 ↔ 76 (34 in both directions). All losses struggle with the same tigers, which again suggests the limitation is in the shared frozen features rather than the loss.
- **Most errors are near misses.** In 68% of failed queries the correct tiger is still ranked second or third.

![Failure examples](figures/fig10_failure_examples.png)

**Figure 10.** Examples of failed queries (seed 42; the first two failures per loss in filename order). Left: query image with its true identity. Right: the best-matching gallery image of the wrongly predicted tiger, and the rank at which the correct tiger was found. The most frequent confusion, tiger 268 retrieved as tiger 271, involves animals photographed in the same enclosure under similar pose, lighting and background.

---

## 9. Reference: pretrained features without training

For reference only (not shown in the figures): the backbone's raw 768-D features, with no head and no training on tigers, score **93.38% Rank-1, 97.50% Rank-5 and 86.13% mAP** on the same test set. These are identical in both Kaggle runs, which confirms the split is unchanged. Projecting those features to 128-D with a random matrix gives 92.29 ± 0.80 Rank-1 and 84.16 ± 0.77 mAP.

The trained 128-D embeddings are 1.5–2.0 Rank-1 points and 0.7–1.3 mAP points below the 768-D features, at one sixth of the size. Their tiger-level bootstrap intervals for mAP all include zero: Triplet −1.06 [−3.58, +1.34], Multi-Similarity −0.72 [−3.00, +1.47], Proxy Anchor −1.30 [−2.87, +0.27]. For Rank-1, the Triplet interval just excludes zero: −2.04 [−4.10, −0.13]. Compared with the random 128-D projection, the trained heads give slightly higher mAP and slightly lower Rank-1, i.e. roughly a tie. **Training on 60 tigers produced compact embeddings, but did not improve on what the pretrained backbone already knew.**

---

## 10. Limitations

1. **Small evaluation sets.** 33 test and 14 validation tigers. Validation overestimated test (head-only validation 90.1% mAP against 85.1% on test), because both the best epoch and the best configuration were chosen on the same 14 tigers.
2. **Three seeds.** Seed SDs are themselves imprecise, and the bootstrap holds seeds fixed.
3. **One fixed split** of the ATRW labelled pool, not the official ATRW test protocol (whose test labels are not public).
4. **Gallery and query images may come from the same video or encounter.** ATRW has no session metadata, so this could not be ruled out, and it probably makes matching easier than in real field use. A dHash screen flagged 3 near-identical gallery/query pairs (validation tiger 247; test tigers 244 and 250).
5. **Closed set.** Every query tiger is in the gallery. Recognising a new, unregistered tiger was not evaluated.
6. **Post-hoc analysis.** The bootstrap and error analyses were run after the test results were known and are exploratory. The configuration was chosen on validation only.
7. **Images are resized to 224×224 without keeping the aspect ratio**, which distorts stripe patterns.

---

## 11. Conclusions

1. **Freezing the pretrained ViT and training only a small embedding head was the best configuration** on validation, and it improved test results for every loss over fine-tuning the last four blocks: +3.2 Rank-1 for Triplet, +8.4 for Multi-Similarity and +1.1 for Proxy Anchor.
2. **With a frozen backbone, the three losses perform the same:** about 91–92% Rank-1, 98% Rank-5 and 85% mAP on 33 unseen tigers. Every pairwise difference is under 0.6 points, and no bootstrap interval excludes zero.
3. **The choice of loss mattered only when fine-tuning the backbone,** where it set how much the pretrained features were damaged. Proxy Anchor was the most robust and Multi-Similarity the least.
4. **The losses still shape the embedding space differently,** spread out (Triplet, Multi-Similarity) or packed into a narrow cone (Proxy Anchor). This matters for any similarity threshold, but not for ranking.
5. **Proxy Anchor is the practical choice:** it gives the same accuracy, converges in 2–3 epochs, trains in the least time and is the most stable across seeds.
6. With only 60 training tigers, the learned 128-D embeddings come close to, but do not beat, the pretrained 768-D features. More identities, not a different loss, is the likely route to improvement.

---

### Figure index

Every figure is saved as a 300-dpi PNG and a vector PDF (use the PDF in LaTeX). They are sized for a full text width of about 17 cm (6.9 in); Figure 3 is narrower and can be placed at about 70% width.

| Figure | File | Content |
|---|---|---|
| 1 | `fig01_configuration_selection` | Validation mAP of the 4 configurations × 3 losses |
| 2 | `fig02_test_results` | Final test Rank-1, Rank-5, mAP |
| 3 | `fig03_cmc` | Cumulative matching curves |
| 4 | `fig04_loss_differences` | Bootstrap paired differences between losses |
| 5 | `fig05_initial_vs_final` | Initial vs head-only test results |
| 6 | `fig06_validation_curves` | Validation mAP per epoch |
| 7 | `fig07_training_loss` | Training loss per epoch |
| 8 | `fig08_similarity_distributions` | Same vs different tiger similarity |
| 9 | `fig09_per_identity` | Per-tiger Rank-1 heatmap |
| 10 | `fig10_failure_examples` | Example failed queries (PNG only, from the Kaggle run) |

Figures for the initial configuration only (appendix use): `__results___files/report/`, made by `analysis/report_figures.py`.
