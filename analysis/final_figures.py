"""Report figures and statistics for the final (head-only) TigerTrace results.

Run from the repo root:  python analysis/final_figures.py
Reads   results/experiments/    (follow-up Kaggle run: head-only test + all validation runs)
        results_old/evaluation/ (first Kaggle run: initial configuration, for comparison)
Writes  results/figures/figNN_*.png (300 dpi) and .pdf (vector), plus stats.json

Figures are sized for a 6.5-7 inch text width so fonts print at 8-9 pt; titles and
explanations belong in the report captions (see results/RESULTS.md), not in the images.
The pretrained 768-D features are deliberately left out of every figure. The bootstrap is
exploratory (done after the test results were seen).
"""

import json
import shutil
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
NEW = ROOT / "results/experiments"
OLD = ROOT / "results_old/evaluation"
OUT = ROOT / "results/figures"
OUT.mkdir(parents=True, exist_ok=True)

LOSSES = ["triplet_hard", "multi_similarity", "proxy_anchor"]
SEEDS = [42, 43, 44]
LABEL = {"triplet_hard": "Batch-hard Triplet", "multi_similarity": "Multi-Similarity", "proxy_anchor": "Proxy Anchor"}
SHORT = {"triplet_hard": "Triplet", "multi_similarity": "Multi-Sim.", "proxy_anchor": "Proxy Anchor"}
# Categorical slots 1-3 of the validated reference palette (all-pairs safe for 3 series).
COLOR = {"triplet_hard": "#257de0", "multi_similarity": "#f47230", "proxy_anchor": "#00b894"}
INK, INK2, GRID, NEUTRAL = "#191919", "#5f5f5f", "#e8e8e8", "#a0a0a0"
SEED_STYLE = dict(zip(SEEDS, ["-", (0, (4, 2)), (0, (1, 1.5))]))
W = 6.9  # figure width in inches (full text width)
CONFIGS = [  # (key, label) in the order they were tried
    ("original", "Initial\nlast 4 blocks, lr 1e-4"),
    ("big_batch", "Larger batch\n8 tigers × 4 images"),
    ("low_lr", "Lower learning rate\nlr 1e-5"),
    ("head_only", "Head only\nbackbone frozen"),
]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlepad": 6, "axes.labelsize": 8.5, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "legend.fontsize": 8, "axes.edgecolor": "#b5b5b5", "axes.linewidth": 0.7,
    "axes.labelcolor": INK, "axes.titlecolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "legend.handlelength": 1.8, "figure.dpi": 100, "savefig.dpi": 300, "lines.linewidth": 1.5,
    "pdf.fonttype": 42, "svg.fonttype": "none",
})


def load(path):
    return json.loads(Path(path).read_text())


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.03, facecolor="white")
    plt.close(fig)
    print("wrote", name)


def sd(x):
    return float(np.std(x, ddof=1))


def panel(ax, letter, title):
    ax.set_title(f"({letter}) {title}")


def loss_legend(fig, y=1.0, **kw):
    handles = [Line2D([], [], color=COLOR[l], marker="o", linestyle="", markersize=6, label=LABEL[l]) for l in LOSSES]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, y), columnspacing=1.8, **kw)


# ---------------------------------------------------------------- data
R = {(l, s): load(NEW / f"evaluation/{l}_seed{s}/evaluation.json") for l in LOSSES for s in SEEDS}
R0 = {(l, s): load(OLD / f"{l}_seed{s}/evaluation.json") for l in LOSSES for s in SEEDS}
H = {(l, s): load(NEW / f"evaluation/{l}_seed{s}/history.json") for l in LOSSES for s in SEEDS}
PRE = load(NEW / "evaluation/pretrained_features/evaluation.json")
INIT = {s: load(NEW / f"runs_head_only/triplet_hard_seed{s}/initial_validation.json")["summary"]["map"] for s in SEEDS}

val = {}  # (config, loss) -> [best val mAP per seed]
for line in (NEW / "validation_runs.csv").read_text().splitlines()[1:]:
    e, l, s, v, *_ = line.split(",")
    val.setdefault((e, l), []).append(float(v))
for l in LOSSES:
    val["original", l] = [max(x["val_map"] for x in load(OLD / f"{l}_seed{s}/history.json")) for s in SEEDS]


def metric(RR, l, k):
    return [100 * RR[l, s]["summary"][k] for s in SEEDS]


def dot_whisker(ax, x, values, color, size=6.5, dx=0.0, spread=0.06):
    """Mean (filled dot) + sample-SD whisker + individual seeds (small open dots)."""
    m, e = np.mean(values), sd(values)
    ax.scatter(x + dx + np.array([-spread, 0, spread]), values, s=14, facecolor="white", edgecolor=color,
               linewidth=1.0, zorder=3)
    ax.errorbar(x + dx, m, yerr=e, fmt="o", color=color, markersize=size, elinewidth=1.6, capsize=5,
                capthick=1.6, markeredgecolor="white", markeredgewidth=1.0, zorder=4)
    return m, e


# ---------------------------------------------------------------- Fig 1: configuration selection (validation)
fig, ax = plt.subplots(figsize=(W, 3.1))
offsets = dict(zip(LOSSES, [-0.22, 0, 0.22]))
ax.axvspan(2.56, 3.44, color=COLOR["triplet_hard"], alpha=0.07, zorder=0, linewidth=0)
ax.axhline(100 * np.mean(list(INIT.values())), color=NEUTRAL, linewidth=0.9, linestyle=(0, (1, 1.5)), zorder=1)
ax.text(-0.47, 100 * np.mean(list(INIT.values())) - 0.25, "untrained head", fontsize=7, color=INK2, va="top")
for xi, (cfg, _) in enumerate(CONFIGS):
    for l in LOSSES:
        dot_whisker(ax, xi, [100 * v for v in val[cfg, l]], COLOR[l], dx=offsets[l], spread=0.05)
    mean_cfg = 100 * np.mean([np.mean(val[cfg, l]) for l in LOSSES])
    ax.hlines(mean_cfg, xi - 0.36, xi + 0.36, color=INK, linewidth=0.9, linestyle=(0, (3, 2)), zorder=2)
    ax.text(xi, 93.4, f"mean {mean_cfg:.1f}", ha="center", va="bottom", fontsize=8, color=INK,
            fontweight="bold" if cfg == "head_only" else "normal")
ax.set_xticks(range(len(CONFIGS)), [c[1] for c in CONFIGS])
ax.tick_params(axis="x", length=0, pad=5)
ax.grid(axis="x", visible=False)
ax.set_xlim(-0.5, 3.5)
ax.set_ylim(82, 94.6)
ax.set_ylabel("Best validation mAP (%)")
loss_legend(fig, y=0.9)
save(fig, "fig01_configuration_selection")

# ---------------------------------------------------------------- Fig 2: final test results
fig, axes = plt.subplots(1, 3, figsize=(W, 2.6))
for ax, letter, (k, title, lim) in zip(axes, "abc", [("rank1", "Rank-1", (89, 94)), ("rank5", "Rank-5", (96, 99.5)),
                                                    ("map", "mAP", (82, 88))]):
    for xi, l in enumerate(LOSSES):
        m, e = dot_whisker(ax, xi, metric(R, l, k), COLOR[l])
        ax.text(xi + 0.17, m, f"{m:.1f}", va="center", ha="left", fontsize=7.5, color=INK)
    ax.set_xticks(range(3), ["Triplet", "Multi-\nSimilarity", "Proxy\nAnchor"])
    ax.tick_params(axis="x", length=0, labelsize=7.5)
    ax.set_xlim(-0.5, 2.6)
    ax.set_ylim(*lim)
    ax.grid(axis="x", visible=False)
    panel(ax, letter, title)
axes[0].set_ylabel("Test score (%)")
fig.tight_layout(w_pad=1.2)
save(fig, "fig02_test_results")

# ---------------------------------------------------------------- Fig 3: CMC
n = len(PRE["per_identity"])
ranks = np.arange(1, n + 1)
fig, ax = plt.subplots(figsize=(4.6, 2.9))
for l in LOSSES:
    curves = []
    for s in SEEDS:
        r = R[l, s]
        by = {i: np.array([q["rank"] for q in r["queries"] if q["identity"] == i]) for i in r["per_identity"]}
        curves.append([100 * np.mean([np.mean(v <= k) for v in by.values()]) for k in ranks])
    m, e = np.mean(curves, 0), np.std(curves, 0, ddof=1)
    ax.fill_between(ranks, m - e, np.minimum(100, m + e), color=COLOR[l], alpha=0.14, linewidth=0)
    ax.plot(ranks, m, color=COLOR[l], marker="o", markersize=3.5, markeredgecolor="white", markeredgewidth=0.6,
            label=LABEL[l])
ax.set(xlim=(0.7, 10.3), ylim=(89, 100.3), xlabel="Rank k", ylabel="Identification rate (%)")
ax.set_xticks(range(1, 11))
ax.legend(loc="lower right")
save(fig, "fig03_cmc")

# ---------------------------------------------------------------- Fig 4: bootstrap paired differences
ids = sorted(PRE["per_identity"], key=int)
idx = np.random.default_rng(0).integers(0, len(ids), (20000, len(ids)))


def per_id(RR, l, k):
    return np.mean([[RR[l, s]["per_identity"][i][k] for i in ids] for s in SEEDS], 0)


def boot(d):
    b = d[idx].mean(1)
    return 100 * d.mean(), *(100 * np.percentile(b, [2.5, 97.5]))


pairs = [("proxy_anchor", "triplet_hard"), ("multi_similarity", "triplet_hard"), ("proxy_anchor", "multi_similarity")]
stats = {"bootstrap": {}, "improvement_over_initial": {}, "vs_pretrained": {}}
fig, axes = plt.subplots(1, 2, figsize=(W, 1.9), sharey=True)
for ax, letter, k, name in zip(axes, "ab", ["rank1", "map"], ["Rank-1", "mAP"]):
    ax.axvspan(-3.2, 0, color="#f4f4f4", zorder=0, linewidth=0)
    ax.spines["bottom"].set_bounds(-3.2, 3.2)
    ax.axvline(0, color=INK2, linewidth=0.9)
    for yi, (a, b) in enumerate(pairs):
        m, lo, hi = boot(per_id(R, a, k) - per_id(R, b, k))
        stats["bootstrap"][f"{a}-{b}:{k}"] = [m, lo, hi]
        ax.plot([lo, hi], [yi, yi], color=INK, linewidth=1.6, solid_capstyle="round")
        ax.plot(m, yi, "o", color=INK, markersize=5.5, markeredgecolor="white", markeredgewidth=1)
        fmt = lambda v: f"{v:+.2f}".replace("-", "\u2212")
        ax.text(3.45, yi, f"{fmt(m)}  [{fmt(lo)}, {fmt(hi)}]", va="center", fontsize=7.3, color=INK)
    ax.set_xlim(-3.2, 6.6)
    ax.set_xticks([-3, -2, -1, 0, 1, 2, 3])
    ax.set_xlabel(f"Difference in {name} (pp)")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    panel(ax, letter, name)
    for l in LOSSES:
        stats["improvement_over_initial"][f"{l}:{k}"] = boot(per_id(R, l, k) - per_id(R0, l, k))
        p = np.array([PRE["per_identity"][i][k] for i in ids])
        stats["vs_pretrained"][f"{l}:{k}"] = boot(per_id(R, l, k) - p)
axes[0].set_yticks(range(3), [f"{SHORT[a]} − {SHORT[b]}" for a, b in pairs])
axes[0].set_ylim(2.5, -0.5)
fig.tight_layout(w_pad=2)
save(fig, "fig04_loss_differences")

# ---------------------------------------------------------------- Fig 5: initial vs final
fig, axes = plt.subplots(1, 2, figsize=(W, 2.3), sharey=True)
for ax, letter, (k, name, lim) in zip(axes, "ab", [("rank1", "Rank-1", (80, 96)), ("map", "mAP", (74, 90))]):
    for yi, l in enumerate(LOSSES):
        a, b = metric(R0, l, k), metric(R, l, k)
        ma, mb = np.mean(a), np.mean(b)
        y0, y1 = yi - 0.14, yi + 0.14
        ax.plot([ma, mb], [y0, y1], color=COLOR[l], linewidth=0.9, alpha=0.5, zorder=2)
        ax.errorbar(ma, y0, xerr=sd(a), fmt="o", color="white", markeredgecolor=COLOR[l], markeredgewidth=1.4,
                    markersize=6, ecolor=COLOR[l], elinewidth=1.1, capsize=3.5, zorder=3)
        ax.errorbar(mb, y1, xerr=sd(b), fmt="o", color=COLOR[l], markeredgecolor="white", markeredgewidth=1,
                    markersize=6.5, ecolor=COLOR[l], elinewidth=1.6, capsize=3.5, zorder=4)
        ax.text(lim[1] - 0.2, yi, f"{mb - ma:+.1f}", va="center", ha="right", fontsize=8, color=INK, fontweight="bold")
    ax.set_xlim(*lim)
    ax.set_xlabel(f"Test {name} (%)")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    panel(ax, letter, name)
axes[0].set_yticks(range(3), [LABEL[l] for l in LOSSES])
axes[0].set_ylim(2.5, -0.5)
handles = [Line2D([], [], marker="o", linestyle="", color="white", markeredgecolor=INK2, markeredgewidth=1.4,
                  markersize=6, label="Initial (last 4 blocks fine-tuned)"),
           Line2D([], [], marker="o", linestyle="", color=INK2, markersize=6.5, label="Head only (backbone frozen)")]
fig.tight_layout(w_pad=1.5)
fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.55, 0.95), columnspacing=2)
save(fig, "fig05_initial_vs_final")

# ---------------------------------------------------------------- Fig 6: validation curves
fig, axes = plt.subplots(1, 3, figsize=(W, 2.25), sharey=True)
for ax, letter, l in zip(axes, "abc", LOSSES):
    for s in SEEDS:
        h = H[l, s]
        ep = [0] + [x["epoch"] for x in h]
        vm = [100 * INIT[s]] + [100 * x["val_map"] for x in h]
        ax.plot(ep, vm, color=COLOR[l], linestyle=SEED_STYLE[s], linewidth=1.3)
        b = R[l, s]["checkpoint_epoch"]
        ax.plot(b, vm[b], marker="*", markersize=9, color=COLOR[l], markeredgecolor=INK, markeredgewidth=0.6, zorder=5)
    ax.set_xlabel("Epoch")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=5))
    panel(ax, letter, LABEL[l])
axes[0].set_ylabel("Validation mAP (%)")
handles = [Line2D([], [], color=INK2, linestyle=SEED_STYLE[s], linewidth=1.3, label=f"seed {s}") for s in SEEDS]
handles.append(Line2D([], [], marker="*", linestyle="", color=INK2, markeredgecolor=INK, markersize=9, label="selected checkpoint"))
fig.tight_layout(w_pad=0.8)
fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.98))
save(fig, "fig06_validation_curves")

# ---------------------------------------------------------------- Fig 7: training loss
fig, axes = plt.subplots(1, 3, figsize=(W, 2.1))
for ax, letter, l in zip(axes, "abc", LOSSES):
    for s in SEEDS:
        h = H[l, s]
        ax.plot([x["epoch"] for x in h], [x["train_loss"] for x in h], color=COLOR[l], linestyle=SEED_STYLE[s], linewidth=1.3)
    ax.set_xlabel("Epoch")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=5))
    panel(ax, letter, LABEL[l])
axes[0].set_ylabel("Training loss")
handles = [Line2D([], [], color=INK2, linestyle=SEED_STYLE[s], linewidth=1.3, label=f"seed {s}") for s in SEEDS]
fig.tight_layout(w_pad=0.8)
fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.98))
save(fig, "fig07_training_loss")

# ---------------------------------------------------------------- Fig 8: similarity distributions
fig, axes = plt.subplots(1, 3, figsize=(W, 2.15), sharex=True)
bins = np.linspace(-0.4, 1, 57)
for ax, letter, l in zip(axes, "abc", LOSSES):
    sim = R[l, 42]["similarities"]
    ax.hist(sim["different_identity"], bins=bins, density=True, color=NEUTRAL, alpha=0.6)
    ax.hist(sim["same_identity"], bins=bins, density=True, color=COLOR[l], alpha=0.8)
    ms, md = np.mean(sim["same_identity"]), np.mean(sim["different_identity"])
    for v, c in [(md, "#707070"), (ms, COLOR[l])]:
        ax.axvline(v, color=c, linewidth=0.9, linestyle=(0, (3, 2)))
    ax.text(0.03, 0.96, f"same {ms:.2f}\ndiff. {md:.2f}", transform=ax.transAxes, va="top", fontsize=7.3, color=INK)
    ax.set_xlabel("Cosine similarity")
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.set_yticks([])
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    panel(ax, letter, LABEL[l])
axes[0].set_xlim(-0.4, 1.02)
handles = [matplotlib.patches.Patch(color=NEUTRAL, alpha=0.6, label="different tiger"),
           matplotlib.patches.Patch(color=INK2, alpha=0.8, label="same tiger (loss colour)"),
           Line2D([], [], color=INK2, linestyle=(0, (3, 2)), linewidth=0.9, label="mean")]
fig.tight_layout(w_pad=0.8)
fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.98))
save(fig, "fig08_similarity_distributions")

# ---------------------------------------------------------------- Fig 9: per-identity rank-1
mat = np.array([[100 * np.mean([R[l, s]["per_identity"][i]["rank1"] for s in SEEDS]) for i in ids] for l in LOSSES])
order = np.argsort(mat.mean(0), kind="stable")
mat, sid = mat[:, order], [ids[j] for j in order]
fig, ax = plt.subplots(figsize=(W, 1.75))
cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
    "blue", ["#eef5fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
im = ax.imshow(mat, aspect="auto", vmin=40, vmax=100, cmap=cmap)
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        if mat[i, j] < 99.5:
            ax.text(j, i, f"{mat[i, j]:.0f}", ha="center", va="center", fontsize=5.8,
                    color="white" if mat[i, j] > 82 else INK)
ax.set_xticks(range(len(sid)), sid, fontsize=6.3, rotation=90)
ax.set_yticks(range(3), [SHORT[l] for l in LOSSES])
ax.tick_params(length=0)
ax.grid(False)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_xlabel("Test tiger (ATRW identity ID), hardest to easiest")
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.012)
cb.set_label("Rank-1 (%)", fontsize=7.5)
cb.ax.tick_params(labelsize=7)
cb.outline.set_visible(False)
save(fig, "fig09_per_identity")

# ---------------------------------------------------------------- Fig 10: failure examples (from Kaggle)
shutil.copy(NEW / "comparison/failure_examples.png", OUT / "fig10_failure_examples.png")

stats["test"] = {l: {k: [float(np.mean(metric(R, l, k))), sd(metric(R, l, k))] for k in ["rank1", "rank5", "map"]} for l in LOSSES}
stats["validation"] = {f"{c}:{l}": [100 * float(np.mean(val[c, l])), 100 * sd(val[c, l])] for c, _ in CONFIGS for l in LOSSES}
(OUT / "stats.json").write_text(json.dumps(stats, indent=1, default=float))
print("done ->", OUT)
