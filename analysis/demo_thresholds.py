"""Where the Gradio demo's default similarity thresholds come from.

Run from the repo root:  python analysis/demo_thresholds.py

For each loss it pools the three head-only seeds and asks, for every test query:
  * known tiger:   is the best gallery match the right tiger AND above the threshold?
  * unknown tiger: with that tiger's own references removed, is the best match above it?
The chosen threshold maximises (known accepted correctly - unknown wrongly accepted).

This uses the TEST tigers, so it only sets a sensible demo default. The rates printed here
are optimistic and are not an open-set recognition result.
"""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "results/experiments/evaluation"

for loss in ("triplet_hard", "multi_similarity", "proxy_anchor"):
    known, correct, unknown = [], [], []
    for seed in (42, 43, 44):
        d = np.load(ROOT / f"{loss}_seed{seed}/embeddings.npz")
        z, role, ids = d["embeddings"], d["roles"].astype(str), d["identities"].astype(str)
        q, g = role == "query", role == "gallery"
        sim, same = z[q] @ z[g].T, ids[q][:, None] == ids[g][None]
        known.append(sim.max(1))
        correct.append(ids[g][sim.argmax(1)] == ids[q])
        unknown.append(np.where(same, -9, sim).max(1))
    known, correct, unknown = map(np.concatenate, (known, correct, unknown))

    def rates(t):
        return (correct & (known >= t)).mean(), (unknown >= t).mean()

    grid = np.round(np.arange(0, 1, 0.01), 2)
    best = max(grid, key=lambda t: rates(t)[0] - rates(t)[1])
    for t in (best, 0.96):
        a, f = rates(t)
        print(f"{loss:17s} threshold {t:.2f}: known accepted correctly {a:.0%}, unknown wrongly accepted {f:.0%}")
