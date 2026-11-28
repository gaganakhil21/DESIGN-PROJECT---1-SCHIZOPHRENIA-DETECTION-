"""Stage 3b: band power + connectivity features (added next to the entropy features).

For each 10 s window and the 9 selected channels:
  * relative band power (Welch): delta 1-4, theta 4-8, alpha 8-13, beta 13-30, gamma 30-40 Hz
        -> 5 bands x 9 channels = 45 features, named  delta_P4, alpha_Cz ...
  * connectivity between channel pairs (36 pairs):
        PLV  (phase locking value)   plv_{band}   mean over pairs, 5 bands
        PLI  (phase lag index)       pli_{band}   mean over pairs, 5 bands
        alpha PLV node strength      plvstr_alpha_{ch}   9 features
Total: 64 new features (91 with the 27 entropy features).
"""
import json
import numpy as np
import pandas as pd
from itertools import combinations
from scipy.signal import welch, butter, sosfiltfilt, hilbert
from joblib import Parallel, delayed
import config

FS = 250
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 40)}
TRIM = FS                                   # 1 s cut from each end after the Hilbert transform (edge effects)
_SOS = {b: butter(4, rng, btype="band", fs=FS, output="sos") for b, rng in BANDS.items()}


def feature_names(channels):
    names = [f"{b}_{c}" for b in BANDS for c in channels]
    names += [f"plv_{b}" for b in BANDS] + [f"pli_{b}" for b in BANDS]
    names += [f"plvstr_alpha_{c}" for c in channels]
    return names


def band_power(win):
    """relative power of each band, per channel -> (5, n_channels)"""
    f, p = welch(win, fs=FS, nperseg=2 * FS, noverlap=FS, axis=-1)
    tot = p[:, (f >= 1) & (f <= 40)].sum(axis=1)
    return np.array([p[:, (f >= lo) & (f < hi)].sum(axis=1) / tot for lo, hi in BANDS.values()])


def connectivity(win):
    """PLV and PLI matrices per band; returns dict band -> (plv, pli), each (n_ch, n_ch)"""
    n = win.shape[0]
    out = {}
    for b, sos in _SOS.items():
        ph = np.angle(hilbert(sosfiltfilt(sos, win, axis=-1), axis=-1))[:, TRIM:-TRIM]
        plv = np.eye(n); pli = np.zeros((n, n))
        for i, j in combinations(range(n), 2):
            d = ph[i] - ph[j]
            plv[i, j] = plv[j, i] = np.abs(np.mean(np.exp(1j * d)))
            pli[i, j] = pli[j, i] = np.abs(np.mean(np.sign(np.sin(d))))
        out[b] = (plv, pli)
    return out


def window_features(win, channels):
    """win: (n_channels, n_samples) for the selected channels -> (values, names)"""
    n = win.shape[0]
    iu = np.triu_indices(n, 1)
    bp = band_power(win)
    cn = connectivity(win)
    vals = list(bp.ravel())
    vals += [cn[b][0][iu].mean() for b in BANDS]
    vals += [cn[b][1][iu].mean() for b in BANDS]
    plv_a = cn["alpha"][0]
    vals += list((plv_a.sum(axis=1) - 1) / (n - 1))
    return np.array(vals), feature_names(channels)


def _vals(win, chans):
    return window_features(win, chans)[0]


def run(window_sec=None):
    W = window_sec or config.WINDOW_SEC
    d = np.load(config.OUT_DIR / f"windows_{W}s_clean.npz", allow_pickle=True)
    X, all_ch = d["X"], list(d["channels"])
    chans = json.load(open(config.OUT_DIR / f"selected_channels_{W}s.json"))
    cols = [all_ch.index(c) for c in chans]
    ent = pd.read_csv(config.OUT_DIR / f"entropy_features_{W}s.csv")
    print(f"Stage 3b: {len(ent)} windows x {len(chans)} channels ({', '.join(chans)})", flush=True)
    res = Parallel(n_jobs=config.N_JOBS, verbose=5)(
        delayed(_vals)(X[int(w)][cols], chans) for w in ent.window)
    names = feature_names(chans)
    sp = pd.DataFrame(np.array(res), columns=names)
    sp.insert(0, "window", ent.window.values); sp.insert(0, "label", ent.label.values); sp.insert(0, "subject", ent.subject.values)
    sp.to_csv(config.OUT_DIR / f"spectral_features_{W}s.csv", index=False)
    allf = ent.merge(sp.drop(columns="label"), on=["subject", "window"], how="inner")
    allf.to_csv(config.OUT_DIR / f"all_features_{W}s.csv", index=False)
    print(f"saved spectral_features_{W}s.csv ({len(names)} features) and all_features_{W}s.csv ({allf.shape[1] - 3} features)")
    # quick look: which new features separate the groups?
    from scipy.stats import mannwhitneyu
    sub = sp.groupby("subject").mean(numeric_only=True)
    lab = sp.groupby("subject").label.first()
    rows = []
    for c in names:
        a, b = sub.loc[lab == 1, c], sub.loc[lab == 0, c]
        rows.append((c, a.mean(), b.mean(), mannwhitneyu(a, b).pvalue))
    t = pd.DataFrame(rows, columns=["feature", "patient_mean", "healthy_mean", "p"]).sort_values("p")
    t.to_csv(config.OUT_DIR / f"spectral_group_summary_{W}s.csv", index=False)
    print("\nsmallest p-values (per-subject means, 14 vs 14, no correction):")
    print(t.head(8).to_string(index=False))
    return allf
