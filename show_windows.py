"""
Show what the windows look like (for your mentor / viva).

  python show_windows.py                 -> healthy h01 and schizophrenia s01, seconds 6-10 (window 2), side by side
  python show_windows.py h05 3           -> subject h05, window number 3 (seconds 11-15), one subject
  python show_windows.py h01 s01 2       -> any two subjects side by side, window number 2
  python show_windows.py cut h01         -> picture of how a recording is cut into back-to-back windows (channel O1)
Add  --save  to write a PNG into the outputs folder instead of opening a window.
Window numbers start at 1:  window 1 = seconds 1-5, window 2 = seconds 6-10, window 3 = seconds 11-15 ...
(The windows come from outputs/windows_<WINDOW_SEC>s_clean.npz made by run_stage1_preprocess.py.
 Windows that were removed as artifacts leave no gap here: window numbers count the kept windows.)
"""
import sys
import numpy as np
import matplotlib
if "--save" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config

args = [a for a in sys.argv[1:] if a != "--save"]
SAVE = "--save" in sys.argv
W = config.WINDOW_SEC

d = np.load(config.OUT_DIR / f"windows_{W}s_clean.npz")
X, y, subject, channels = d["X"], d["y"], d["subject"], [str(c) for c in d["channels"]]
SF = 250


def get_window(sid, number):
    idx = np.where(subject == sid)[0]
    if number < 1 or number > len(idx):
        raise SystemExit(f"{sid} has windows 1 to {len(idx)}")
    return X[idx[number - 1]]


def draw(ax, sid, number):
    win = get_window(sid, number)
    t0 = (number - 1) * W
    t = np.arange(win.shape[1]) / SF + t0
    for i, c in enumerate(channels):
        ax.plot(t, win[i] - win[i].mean() - i * 80, lw=0.8, color="#2A6FB0" if sid.startswith("h") else "#C8651B")
        ax.text(t[0] - 0.05 * W / 5, -i * 80, c, ha="right", va="center", fontsize=9)
    ax.set_yticks([]); ax.set_xlim(t[0], t[-1]); ax.set_xlabel("time in recording (s)")
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    kind = "healthy" if sid.startswith("h") else "schizophrenia"
    ax.set_title(f"{sid} ({kind}) - seconds {t0 + 1}-{t0 + W}", loc="left", fontweight="bold")


if args and args[0] == "cut":
    sid = args[1] if len(args) > 1 else "h01"
    ch = channels.index("O1")
    n = 6
    sig = np.concatenate([get_window(sid, k)[ch] for k in range(1, n + 1)])
    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.plot(np.arange(len(sig)) / SF, sig, lw=0.8, color="#2A6FB0")
    for k in range(n + 1):
        ax.axvline(k * W, ls="--", color="k", alpha=0.5)
    for k in range(n):
        ax.text(k * W + W / 2, ax.get_ylim()[1] * 0.92, f"window {k + 1}", ha="center")
    ax.set_xlabel("seconds"); ax.set_ylabel("O1 (uV)")
    ax.set_title(f"{sid}: the recording cut into back-to-back {W} s windows (channel O1)", loc="left", fontweight="bold")
    name = f"cut_{sid}.png"
else:
    nums = [a for a in args if a.isdigit()]
    subs = [a for a in args if not a.isdigit()] or ["h01", "s01"]
    number = int(nums[0]) if nums else 2
    fig, axes = plt.subplots(1, len(subs), figsize=(6.5 * len(subs), 8), squeeze=False)
    for ax, sid in zip(axes[0], subs):
        draw(ax, sid, number)
    name = f"windows_{'_'.join(subs)}_w{number}.png"

fig.tight_layout()
if SAVE:
    fig.savefig(config.OUT_DIR / name, dpi=130); print("saved outputs/" + name)
else:
    plt.show()
