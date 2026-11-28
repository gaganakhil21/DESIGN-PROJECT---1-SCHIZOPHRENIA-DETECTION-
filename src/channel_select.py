"""
STAGE 2 - CHANNEL SELECTION
Goal: keep the channels whose signal best separates healthy from schizophrenia subjects.
How:
  1. For every window and channel compute permutation entropy (order 3): a cheap measure of how irregular the signal is.
  2. Average it per subject (each subject counts once, so a subject with many windows cannot dominate).
  3. Score each channel by AUC: how well it separates the patient group from the healthy group.
  4. Stability check: repeat the ranking leaving one subject out each time. A channel that is in the top
     TOP_FOR_STABILITY in most rounds is trusted.
  5. Keep the N_CHANNELS best, sorted by (stability, then effect size).
`rank_channels` only needs subject averages, so later (stage 5) it is re-run on training subjects only.
"""
import json
import numpy as np
from scipy.stats import mannwhitneyu
import config


def perm_entropy3(x):
    """Normalised permutation entropy (order 3, delay 1) along the last axis. x: (..., n_samples) -> (...)"""
    a, b, c = x[..., :-2], x[..., 1:-1], x[..., 2:]
    code = (a < b).astype(np.int8) * 4 + (b < c).astype(np.int8) * 2 + (a < c).astype(np.int8)
    counts = np.stack([(code == k).sum(-1) for k in range(8)], -1).astype(np.float64)
    p = counts / counts.sum(-1, keepdims=True)
    h = -np.where(p > 0, p * np.log(np.where(p > 0, p, 1)), 0).sum(-1)
    return h / np.log(6)


def window_entropy(X, chunk=500):
    """(n_windows, n_channels, n_samples) -> (n_windows, n_channels)"""
    return np.concatenate([perm_entropy3(X[i:i + chunk]) for i in range(0, len(X), chunk)])


def subject_means(PE, subject, y):
    subs = sorted(set(subject))
    M = np.array([PE[subject == s].mean(0) for s in subs])
    ys = np.array([y[subject == s][0] for s in subs])
    return subs, M, ys


def auc_per_channel(M, ys):
    n1, n0 = (ys == 1).sum(), (ys == 0).sum()
    return np.array([mannwhitneyu(M[ys == 1, j], M[ys == 0, j]).statistic / (n1 * n0) for j in range(M.shape[1])])


def rank_channels(M, ys, n_keep=None, top=None):
    """Return (selected channel indices in order, AUC, p-values, stability counts)."""
    n_keep = n_keep or config.N_CHANNELS
    top = top or config.TOP_FOR_STABILITY
    auc = auc_per_channel(M, ys)
    pv = np.array([mannwhitneyu(M[ys == 1, j], M[ys == 0, j]).pvalue for j in range(M.shape[1])])
    freq = np.zeros(M.shape[1], int)
    for i in range(len(ys)):
        m = np.ones(len(ys), bool); m[i] = False
        freq[np.argsort(-np.abs(auc_per_channel(M[m], ys[m]) - 0.5))[:top]] += 1
    order = sorted(range(M.shape[1]), key=lambda j: (-freq[j], -abs(auc[j] - 0.5)))
    return order[:n_keep], order, auc, pv, freq


def run(window_sec=None):
    window_sec = window_sec or config.WINDOW_SEC
    d = np.load(config.OUT_DIR / f"windows_{window_sec}s_clean.npz")
    X, y, subject, ch = d["X"], d["y"], d["subject"], [str(c) for c in d["channels"]]

    PE = window_entropy(X)
    subs, M, ys = subject_means(PE, subject, y)
    selected, order, auc, pv, freq = rank_channels(M, ys)

    n = len(subs)
    print(f"Window = {window_sec} s | {n} subjects | keeping {config.N_CHANNELS} of {len(ch)} channels\n")
    print(f"{'channel':8s}{'AUC':>6s}{'p-value':>9s}{'stable (of ' + str(n) + ')':>16s}   schizophrenia vs healthy")
    for j in order:
        mark = "   <- selected" if j in selected else ""
        side = "lower" if auc[j] < 0.5 else "higher"
        print(f"{ch[j]:8s}{auc[j]:6.2f}{pv[j]:9.3f}{freq[j]:16d}   {side}{mark}")
    names = [ch[j] for j in selected]
    print("\nSELECTED:", names)

    json.dump(names, open(config.OUT_DIR / f"selected_channels_{window_sec}s.json", "w"))
    with open(config.OUT_DIR / f"channel_ranking_{window_sec}s.csv", "w") as f:
        f.write("channel,AUC,p_value,times_in_top,selected\n")
        for j in order:
            f.write(f"{ch[j]},{auc[j]:.3f},{pv[j]:.3f},{freq[j]},{j in selected}\n")
    return names, (ch, order, selected, auc, pv, freq, n)
