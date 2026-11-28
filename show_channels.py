"""Bar chart of the channel ranking (for slides).   python show_channels.py [--save]"""
import sys
import numpy as np
import matplotlib
if "--save" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config
from src.channel_select import run

names, (ch, order, selected, auc, pv, freq, n) = run()
fig, ax = plt.subplots(figsize=(10, 4.5))
cols = ["#2A6FB0" if j in selected else "#B8C2CE" for j in order]
ax.bar([ch[j] for j in order], [freq[j] for j in order], color=cols)
ax.set_ylabel(f"rounds in top {config.TOP_FOR_STABILITY} (of {n})")
ax.set_title(f"Channel stability: blue = the {config.N_CHANNELS} selected channels", loc="left", fontweight="bold")
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
fig.tight_layout()
if "--save" in sys.argv:
    fig.savefig(config.OUT_DIR / "channel_stability.png", dpi=130); print("saved outputs/channel_stability.png")
else:
    plt.show()
