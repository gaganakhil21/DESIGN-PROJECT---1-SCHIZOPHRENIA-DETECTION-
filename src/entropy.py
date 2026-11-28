"""
STAGE 3 - ENTROPY EXTRACTION
For every selected window and channel compute three numbers describing how irregular the signal is:
  permutation entropy : how varied the up/down ordering patterns of 3 neighbouring samples are   (0..1)
  sample entropy      : how unpredictable the signal is (do similar stretches stay similar one step later?)
  fuzzy entropy       : like sample entropy, but with a soft similarity rule, more stable on short signals
Each subject contributes ENTROPY_BUDGET_SEC seconds of signal (e.g. 100 windows of 5 s, or 50 of 10 s),
spread evenly over the recording, so every subject counts about equally.
Progress is saved per subject, so the stage can be stopped and restarted.
"""
import json, time
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from joblib import Parallel, delayed
import config


# ------------------------------------------------------------------ the three entropies
def perm_entropy(x):                                     # order 3, delay 1
    a, b, c = x[:-2], x[1:-1], x[2:]
    code = (a < b) * 4 + (b < c) * 2 + (a < c)
    p = np.bincount(code, minlength=8) / len(code)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(6))


def sample_entropy(x, m=2, r=0.2):
    x = (x - x.mean()) / x.std()                         # tolerance r = 0.2 x std
    n = len(x) - m
    D = np.abs(x[:, None] - x[None, :]).astype(np.float32)
    Dm = D[:n, :n]
    for k in range(1, m):
        Dm = np.maximum(Dm, D[k:n + k, k:n + k])         # Chebyshev distance of length-m templates
    Dm1 = np.maximum(Dm, D[m:n + m, m:n + m])            # length m+1
    B = ((Dm <= r).sum() - n) / 2
    A = ((Dm1 <= r).sum() - n) / 2
    return float(-np.log(A / B)) if A > 0 and B > 0 else np.nan


def fuzzy_entropy(x, m=2, r=0.2, nexp=2):
    x = (x - x.mean()) / x.std()
    n = len(x) - m

    def phi(mm):
        e = np.stack([x[i:i + n] for i in range(mm)], 1)
        e = e - e.mean(1, keepdims=True)                 # remove each template's own baseline
        S = np.exp(-(cdist(e, e, "chebyshev") ** nexp) / r)
        return (S.sum() - n) / (n * (n - 1))
    return float(np.log(phi(m)) - np.log(phi(m + 1)))


def window_features(win):                                # win: (n_channels, n_samples)
    win = win.astype(np.float64)
    return ([perm_entropy(s) for s in win] + [sample_entropy(s) for s in win] + [fuzzy_entropy(s) for s in win])


# ------------------------------------------------------------------ one subject
def subject_rows(sid, label, picks, Xsub):
    t = time.time()
    F = np.array([window_features(w) for w in Xsub])
    return sid, label, picks, F, time.time() - t


# ------------------------------------------------------------------ whole stage
def run(window_sec=None):
    window_sec = window_sec or config.WINDOW_SEC
    d = np.load(config.OUT_DIR / f"windows_{window_sec}s_clean.npz")
    X, y, subject, ch = d["X"], d["y"], d["subject"], [str(c) for c in d["channels"]]
    selected = json.load(open(config.OUT_DIR / f"selected_channels_{window_sec}s.json"))
    cols = [ch.index(c) for c in selected]
    names = [f"{e}_{c}" for e in ("perm", "sample", "fuzzy") for c in selected]
    per_subject = max(1, int(config.ENTROPY_BUDGET_SEC // window_sec))

    cache = config.OUT_DIR / f"cache_entropy_{window_sec}s"
    cache.mkdir(exist_ok=True)
    tasks = []
    for sid in sorted(set(subject)):
        if (cache / f"{sid}.csv").exists():
            continue
        w = np.where(subject == sid)[0]
        picks = w[np.linspace(0, len(w) - 1, min(per_subject, len(w))).round().astype(int)]
        tasks.append((sid, int(y[w[0]]), picks, X[picks][:, cols, :]))
    done_before = len(set(subject)) - len(tasks)
    print(f"Window {window_sec} s | channels {selected} | {per_subject} windows per subject")
    print(f"{done_before} subjects already done, {len(tasks)} to go (first run: about 5-20 min depending on your CPU)\n")

    t0 = time.time()
    results = Parallel(n_jobs=config.N_JOBS, return_as="generator_unordered")(
        delayed(subject_rows)(*t) for t in tasks)
    for k, (sid, label, picks, F, secs) in enumerate(results, 1):
        df = pd.DataFrame(F, columns=names)
        df.insert(0, "window", picks); df.insert(0, "label", label); df.insert(0, "subject", sid)
        df.to_csv(cache / f"{sid}.csv", index=False)                 # saved right away -> restartable
        print(f"  {sid} done ({k}/{len(tasks)}) in {secs:.0f}s | total elapsed {(time.time() - t0) / 60:.1f} min", flush=True)

    out = pd.concat([pd.read_csv(p) for p in sorted(cache.glob("*.csv"))], ignore_index=True)
    out_path = config.OUT_DIR / f"entropy_features_{window_sec}s.csv"
    out.to_csv(out_path, index=False)
    print(f"\nNaNs: {int(out.isna().sum().sum())} | saved {out_path.name} {out.shape[0]} windows x {len(names)} features")
    return out_path
