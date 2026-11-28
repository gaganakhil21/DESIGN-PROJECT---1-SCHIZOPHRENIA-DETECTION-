"""Chart of the feature ranking (for slides).   python show_features.py [--save]"""
import sys
import numpy as np
import matplotlib
if "--save" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config
from src.features import run

W = config.WINDOW_SEC
feats, mi, rw, keep_m, keep_r, pca = run()
order = np.argsort(-mi)
fig, axes = plt.subplots(1, 3, figsize=(15, 5.5), gridspec_kw={"width_ratios": [1.2, 1.2, 0.8]})
for ax, vals, keep, title in ((axes[0], mi, keep_m, f"mRMR: relevance (top {config.N_FEATURES} picked in blue)"),
                              (axes[1], rw, keep_r, f"ReliefF: weight (top {config.N_FEATURES} picked in orange)")):
    idx = np.argsort(-vals)
    ax.barh([feats[i] for i in idx][::-1], [vals[i] for i in idx][::-1],
            color=[("#2A6FB0" if ax is axes[0] else "#C8651B") if i in keep else "#B8C2CE" for i in idx][::-1])
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
ev = pca.explained_variance_ratio_
axes[2].bar(range(1, len(ev) + 1), np.cumsum(ev) * 100, color="#1F7A6B")
axes[2].set_xlabel("number of PCA components"); axes[2].set_ylabel("% of information kept")
axes[2].set_title("PCA: information kept", loc="left", fontsize=10, fontweight="bold")
for sp in ("top", "right"):
    axes[2].spines[sp].set_visible(False)
fig.suptitle(f"Feature reduction, {W} s windows", x=0.01, ha="left")
fig.tight_layout()
if "--save" in sys.argv:
    fig.savefig(config.OUT_DIR / f"features_{W}s.png", dpi=130); print("saved outputs/" + f"features_{W}s.png")
else:
    plt.show()
