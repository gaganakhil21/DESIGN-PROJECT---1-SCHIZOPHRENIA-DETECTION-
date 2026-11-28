"""
STAGE 1 - PREPROCESSING
Same steps as the mentor's preprocessing.ipynb:
   read EDF -> band-pass filter 0.1-40 Hz -> fixed-length windows (epochs) -> baseline (0, 0)
Then artifact removal (drop flat / spiking windows).
"""
import re
import numpy as np
import mne
import config

mne.set_log_level("ERROR")


def subject_id(path):
    """'h01.edf' -> 'h01'"""
    return re.search(r"([sh]\d{2})", path.name).group(1)


def label_of(sid):
    """0 = healthy (h..), 1 = schizophrenia (s..)"""
    return 0 if sid.startswith("h") else 1


def epoch_file(path, window_sec):
    """One .edf file -> array (n_windows, n_channels, n_samples) in microvolts."""
    raw = mne.io.read_raw_edf(path, preload=True)                       # 1. read
    raw.pick(config.CHANNELS)                                           #    19 EEG channels, fixed order
    sf = raw.info["sfreq"]                                              #    250 Hz
    filt = raw.filter(config.LOW_HZ, config.HIGH_HZ)                    # 2. band-pass 0.1-40 Hz
    events = mne.make_fixed_length_events(filt, id=1, start=0, stop=None,
                                          duration=window_sec, first_samp=True, overlap=0.0)   # 3. cut windows
    epochs = mne.Epochs(filt, events, baseline=(0, 0), tmin=0,
                        tmax=window_sec - 1.0 / sf, preload=True)       # 4. exactly window_sec long
    return (epochs.get_data() * 1e6).astype(np.float32)


def bad_window_mask(X):
    """True for windows to drop: a flat channel, or a huge spike."""
    flat = (X.std(axis=2) < config.FLAT_SD_UV).any(axis=1)
    spike = np.abs(X).max(axis=(1, 2)) > config.SPIKE_UV
    return flat, spike


def run(window_sec=None):
    window_sec = window_sec or config.WINDOW_SEC
    files = sorted(config.DATA_DIR.glob("*.edf"))
    if not files:
        raise SystemExit(f"No .edf files found in {config.DATA_DIR}")
    print(f"Window = {window_sec} s | {len(files)} files | filter {config.LOW_HZ}-{config.HIGH_HZ} Hz")

    X_all, y_all, s_all, rows = [], [], [], []
    for path in files:
        sid = subject_id(path)
        X = epoch_file(path, window_sec)
        flat, spike = bad_window_mask(X)
        keep = ~(flat | spike)
        X_all.append(X[keep]); y_all += [label_of(sid)] * int(keep.sum()); s_all += [sid] * int(keep.sum())
        rows.append((sid, label_of(sid), len(X), int(keep.sum())))
        print(f"  {sid}: {len(X):4d} windows -> {int(keep.sum()):4d} kept  (flat {int(flat.sum())}, spike {int(spike.sum())})")

    X = np.concatenate(X_all); y = np.array(y_all, dtype=np.int8); subject = np.array(s_all)
    out = config.OUT_DIR / f"windows_{window_sec}s_clean.npz"
    np.savez_compressed(out, X=X, y=y, subject=subject, channels=np.array(config.CHANNELS), sfreq=250.0)
    with open(config.OUT_DIR / f"cleaning_summary_{window_sec}s.csv", "w") as f:
        f.write("subject,label,windows_before,windows_after\n")
        for sid, lab, a, b in rows:
            f.write(f"{sid},{'healthy' if lab == 0 else 'schizophrenia'},{a},{b}\n")
    print(f"\nTOTAL kept: {len(X)} windows of shape {X.shape[1:]} | healthy {(y == 0).sum()} | schizophrenia {(y == 1).sum()}")
    print(f"Saved {out.name}")
    return out
