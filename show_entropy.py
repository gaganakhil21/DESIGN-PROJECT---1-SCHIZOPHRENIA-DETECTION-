"""
Show the entropy results (for your mentor / viva).

  python show_entropy.py            -> healthy vs schizophrenia comparison for all 27 features (one dot = one subject)
  python show_entropy.py h01 3      -> the entropy numbers of subject h01's 3rd calculated window (table + bars)
Add  --save  to write PNG files into the outputs folder instead of opening windows.

Reads outputs/entropy_features_<WINDOW_SEC>s.csv (made by run_stage3_entropy.py).
"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
import matplotlib
if "--save" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config

SAVE = "--save" in sys.argv
args = [a for a in sys.argv[1:] if a != "--save"]
W = config.WINDOW_SEC
BLUE, ORANGE = "#2A6FB0", "#C8651B"
KINDS = [("perm", "Permutation entropy"), ("sample", "Sample entropy"), ("fuzzy", "Fuzzy entropy")]

df = pd.read_csv(config.OUT_DIR / f"entropy_features_{W}s.csv")
feats = [c for c in df.columns if c not in ("subject", "label", "window")]
channels = [c.split("_", 1)[1] for c in feats if c.startswith("perm_")]


def finish(fig, name):
    fig.tight_layout()
    if SAVE:
        fig.savefig(config.OUT_DIR / name, dpi=130); print("saved outputs/" + name)
    else:
        plt.show()


if len(args) >= 1:
    # ---------------------------------------------------------------- one window
    sid = args[0]
    n = int(args[1]) if len(args) > 1 else 1
    rows = df[df.subject == sid].sort_values("window").reset_index(drop=True)
    if n < 1 or n > len(rows):
        raise SystemExit(f"{sid} has calculated windows 1 to {len(rows)}")
    row = rows.iloc[n - 1]
    first = int(np.where(np.load(config.OUT_DIR / f"windows_{W}s_clean.npz")["subject"] == sid)[0][0])
    pos = int(row.window) - first                          # position of this window inside the subject's recording
    t0 = pos * W
    kind = "healthy" if sid.startswith("h") else "schizophrenia"
    table = pd.DataFrame({title: [row[f"{k}_{c}"] for c in channels] for k, title in KINDS}, index=channels).T.round(3)
    print(f"\n{sid} ({kind}) - calculated window {n} = seconds {t0 + 1}-{t0 + W}\n")
    print(table.to_string())
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for ax, (k, title) in zip(axes, KINDS):
        ax.bar(channels, [row[f"{k}_{c}"] for c in channels], color=BLUE if sid.startswith("h") else ORANGE)
        ax.set_title(title, loc="left", fontweight="bold")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.suptitle(f"{sid} ({kind}), seconds {t0 + 1}-{t0 + W}", x=0.01, ha="left")
    finish(fig, f"entropy_{sid}_w{n}.png")
else:
    # ---------------------------------------------------------------- group comparison
    sub = df.groupby(["subject", "label"])[feats].mean().reset_index()      # one row per subject
    h, s = sub[sub.label == 0], sub[sub.label == 1]
    rows = []
    for f in feats:
        u = mannwhitneyu(s[f], h[f])
        rows.append((f, h[f].mean(), s[f].mean(), s[f].mean() - h[f].mean(), u.statistic / (len(s) * len(h)), u.pvalue))
    summ = pd.DataFrame(rows, columns=["feature", "healthy_mean", "schizophrenia_mean", "difference", "AUC", "p_value"])
    summ.round(4).to_csv(config.OUT_DIR / f"entropy_group_summary_{W}s.csv", index=False)
    print(f"{len(h)} healthy and {len(s)} schizophrenia subjects (each subject = average of its windows)\n")
    print("Features that separate the groups best (AUC far from 0.5):\n")
    top = summ.reindex((summ.AUC - 0.5).abs().sort_values(ascending=False).index).head(8)
    print(top.round(3).to_string(index=False))
    print(f"\nFull table saved to outputs/entropy_group_summary_{W}s.csv")

    fig, axes = plt.subplots(3, 1, figsize=(12, 9.5))
    rng = np.random.RandomState(0)
    for ax, (k, title) in zip(axes, KINDS):
        for i, c in enumerate(channels):
            for off, grp, col in ((-0.19, h, BLUE), (0.19, s, ORANGE)):
                v = grp[f"{k}_{c}"].values
                ax.boxplot(v, positions=[i + off], widths=0.3, showfliers=False, patch_artist=True,
                           boxprops=dict(facecolor="white", edgecolor=col), medianprops=dict(color=col, lw=2),
                           whiskerprops=dict(color=col), capprops=dict(color=col))
                ax.scatter(i + off + rng.uniform(-0.07, 0.07, len(v)), v, s=9, color=col, alpha=0.6, zorder=3)
        ax.set_xticks(range(len(channels))); ax.set_xticklabels(channels)
        ax.set_title(title, loc="left", fontweight="bold")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].scatter([], [], color=BLUE, label=f"healthy (n={len(h)})")
    axes[0].scatter([], [], color=ORANGE, label=f"schizophrenia (n={len(s)})")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=2, loc="upper right")
    fig.suptitle(f"Entropy by channel, {W} s windows: one dot = one subject", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    finish(fig, f"entropy_comparison_{W}s.png")
