"""Convert ASEEG (Zenodo 18029536) .mat recordings into .edf files this project can screen.
These .mat files hold one array 'preprocessed_data' (samples x 19), already filtered, 5 min = 38,400 samples -> 128 Hz,
channels in the standard 10-20 order that config.CHANNELS uses. Output: 250 Hz EDF (what the project was trained on).
Run:  python mat_to_edf.py  <folder with .mat files>  [out_folder]      (needs: pip install h5py mne edfio)"""
import sys
from pathlib import Path
import numpy as np
import h5py
import mne
from scipy.signal import resample_poly
import config

FS_IN, FS_OUT = 128, 250


def convert(path, out_dir):
    with h5py.File(path) as h:
        X = np.array(h["preprocessed_data"], dtype=float)          # (samples, 19), microvolts
    X = resample_poly(X, FS_OUT, FS_IN, axis=0)                      # 128 Hz -> 250 Hz (125/64)
    info = mne.create_info(config.CHANNELS, FS_OUT, "eeg")
    raw = mne.io.RawArray(X.T * 1e-6, info, verbose="ERROR")         # MNE wants volts
    out = Path(out_dir) / (Path(path).stem + ".edf")
    mne.export.export_raw(out, raw, fmt="edf", overwrite=True)
    return out, X.shape[0] / FS_OUT


if __name__ == "__main__":
    src = Path(sys.argv[1]); out = Path(sys.argv[2] if len(sys.argv) > 2 else "test_files"); out.mkdir(exist_ok=True)
    for f in sorted(src.glob("*.mat")):
        o, sec = convert(f, out)
        print(f"{f.name} -> {o.name} ({sec:.0f} s)")
