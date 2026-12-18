"""Report figures: trained losses only (no pretrained baseline), zoomed axes.

Usage: python analysis/report_figures.py [evaluation_dir] [output_dir]
"""

import shutil
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tiger_reid import compare as cmp  # noqa: E402

plt = cmp.plt
evaluation = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results_old/evaluation"
out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "__results___files/report"
out.mkdir(parents=True, exist_ok=True)

# 1. Re-run the standard comparison with the pretrained baseline dropped.
_load = cmp.load_results
cmp.load_results = lambda root: _load(root)[:2] + (None,)
cmp.compare(Namespace(evaluation=str(evaluation), output=str(out), manifest=None, prepared=None))
config, results, _ = cmp.load_results(evaluation)
methods = config["methods"]
(out / "pretrained_baseline.json").unlink(missing_ok=True)

# Failure examples need the raw images; the Kaggle copy has no pretrained rows.
kaggle_failures = ROOT / "__results___files/__results___14_3.png"
if len(sys.argv) <= 1 and kaggle_failures.exists():
    shutil.copy(kaggle_failures, out / "failure_examples.png")

plt.style.use("seaborn-v0_8-whitegrid")

# 2. Retrieval bars with a zoomed y-axis so the seed-SD whiskers are visible.
fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
for ax, key, title in zip(
    axes,
    ["rank1", "rank5", "map"],
    ["Identity Rank-1", "Identity Rank-5", "Image retrieval mAP"],
):
    vals = {m: [100 * r["summary"][key] for r in results if r["method"] == m] for m in methods}
    means = [np.mean(vals[m]) for m in methods]
    sds = [np.std(vals[m], ddof=1) for m in methods]
    x = np.arange(len(methods))
    ax.bar(x, means, width=0.6, color=[cmp.COLORS[m] for m in methods])
    ax.errorbar(x, means, yerr=sds, fmt="none", ecolor="black", elinewidth=1.6, capsize=9, capthick=1.6)
    for xi, m, sd in zip(x, means, sds):
        ax.text(xi, m + sd + 0.4, f"{m:.1f} ± {sd:.1f}", ha="center", va="bottom", fontsize=9)
    lo = min(np.min(vals[m]) for m in methods)
    ax.set_ylim(np.floor((lo - 6) / 5) * 5, 100.5 if key == "rank5" else min(100, max(means) + max(sds) + 4))
    ax.set_xticks(x, [cmp.LABELS[m] for m in methods], rotation=15, ha="right")
    ax.set(title=title, ylabel="Macro average (%)")
fig.suptitle(
    "Final test retrieval (mean of 3 training seeds); error bars: sample SD across seeds\n"
    "Note: y-axes do not start at zero",
    fontsize=11,
)
cmp.figure_save(fig, out / "retrieval.png")

# 3. CMC zoomed into the informative region (low ranks, high rates).
n = len(results[0]["per_identity"])
ranks = np.arange(1, n + 1)
fig, ax = plt.subplots(figsize=(8, 5))
for method in methods:
    curves = []
    for r in (r for r in results if r["method"] == method):
        by_id = {i: np.array([q["rank"] for q in r["queries"] if q["identity"] == i]) for i in r["per_identity"]}
        curves.append([np.mean([np.mean(v <= k) for v in by_id.values()]) for k in ranks])
    mean = np.mean(curves, axis=0) * 100
    std = np.std(curves, axis=0, ddof=1) * 100
    ax.plot(ranks, mean, marker="o", markersize=4, label=cmp.LABELS[method], color=cmp.COLORS[method])
    ax.fill_between(ranks, mean - std, np.minimum(100, mean + std), color=cmp.COLORS[method], alpha=0.18)
ax.set(
    xlabel="Rank (unique identities)",
    ylabel="Macro identification rate (%)",
    title="Cumulative matching curves (shaded: ±1 SD across seeds)",
    xlim=(1, 10),
    ylim=(78, 100.5),
)
ax.set_xticks(range(1, 11))
ax.legend(loc="lower right")
cmp.figure_save(fig, out / "cmc.png")

print("Report figures written to", out)
