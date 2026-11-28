"""
STAGE 5 - QUANTUM ENCODING  (Qiskit ZZ feature map -> quantum kernel)
  1. Each window is N_FEATURES numbers (the reduced entropy features), scaled to rotation angles 0..pi*ANGLE_SCALE.
  2. The ZZ feature map writes those numbers into the state of N_FEATURES qubits:
        Hadamard on every qubit -> rotate qubit i by an angle from feature i
        -> entangle neighbouring qubits with an angle from feature i x feature i+1      (repeated FEATURE_MAP_REPS times)
  3. Two windows are "similar" if their quantum states overlap:   K(a, b) = |<state(a) | state(b)>|^2
     This table of similarities is the quantum kernel.  The QSVM (stage 6) is an SVM that uses it.
States are computed exactly with a statevector simulation: no quantum computer is needed at this size.
Too sharp a kernel (everything looks different from everything else) memorises instead of learning,
so the angle scale and the number of layers are the knobs to tune; a small table below shows their effect.
"""
import json
import numpy as np
import pandas as pd
from qiskit.circuit.library import ZZFeatureMap
from qiskit.quantum_info import Statevector
import config
from src.features import reduce, meta_columns, load_table


def make_feature_map(n_qubits, reps=None, entanglement=None):
    return ZZFeatureMap(feature_dimension=n_qubits, reps=reps or config.FEATURE_MAP_REPS,
                        entanglement=entanglement or config.ENTANGLEMENT)


def to_angles(Xtr, Xte, scale=None):
    """Min-max scale each feature to 0..pi*scale using the TRAIN range (test values are clipped)."""
    scale = scale or config.ANGLE_SCALE
    lo, hi = Xtr.min(0), Xtr.max(0)
    f = lambda A: np.clip((A - lo) / (hi - lo + 1e-12), 0, 1) * np.pi * scale
    return f(Xtr), f(Xte)


def encode(angles, fmap):
    """(n_windows, n_qubits) angles -> (n_windows, 2**n_qubits) complex quantum states"""
    return np.array([Statevector(fmap.assign_parameters(a)).data for a in angles])


def kernel(SA, SB):
    return np.abs(SA.conj() @ SB.T) ** 2


def subset(df, per_subject=None):
    per = per_subject or config.Q_PER_SUBJECT
    return pd.concat([g.iloc[np.linspace(0, len(g) - 1, per).round().astype(int)]
                      for _, g in df.groupby("subject")]).reset_index(drop=True)


def alignment(K, y):
    """How well the kernel matches the labels (centred kernel-target alignment, -1..1; higher = better)."""
    s = np.where(y == 1, 1.0, -1.0)
    n = len(y)
    H = np.eye(n) - 1.0 / n
    Kc, Yc = H @ K @ H, H @ np.outer(s, s) @ H
    return float((Kc * Yc).sum() / (np.linalg.norm(Kc) * np.linalg.norm(Yc)))


def run(window_sec=None):
    window_sec = window_sec or config.WINDOW_SEC
    df, feats = load_table(window_sec)
    sub = subset(df)
    y, subj = sub["label"].values, sub["subject"].values
    n_q = config.N_FEATURES

    # use the SAME features Stage 4 selected (selected_features_{W}s.json), so every stage agrees
    sel_file = config.OUT_DIR / f"selected_features_{window_sec}s.json"
    if config.REDUCTION in ("mrmr", "relieff") and sel_file.exists():
        names = json.load(open(sel_file))[config.REDUCTION][:n_q]
        n_q = len(names)
        Z = sub[names].values
        Z = np.where(np.isnan(Z), np.nanmedian(Z, axis=0), Z)
        X = (Z - Z.mean(0)) / (Z.std(0) + 1e-12)
    else:
        X, _, kept = reduce(sub[feats].values, y, sub[feats].values, config.REDUCTION, n_q)
        names = [feats[i] for i in kept] if config.REDUCTION != "pca" else [f"PC{i+1}" for i in range(n_q)]
    print(f"Window {window_sec} s | {len(sub)} windows ({config.Q_PER_SUBJECT}/subject) | {n_q} qubits | reduction: {config.REDUCTION}")
    print("features -> qubits:", {f"q_{i}": n for i, n in enumerate(names)})
    fmap = make_feature_map(n_q)
    print("\nFeature map (one box = the whole ZZ feature map, repeated", config.FEATURE_MAP_REPS, "times):")
    print(fmap.draw(output="text", fold=100))
    try:
        fmap.decompose().draw(output="mpl", fold=40, filename=str(config.OUT_DIR / f"zz_feature_map_{window_sec}s.png"))
    except Exception as e:
        print("(circuit picture skipped:", e, ")")

    A, _ = to_angles(X, X)
    S = encode(A, fmap)
    K = kernel(S, S)
    same = y[:, None] == y[None, :]
    off = ~np.eye(len(y), dtype=bool)
    print(f"\nkernel {K.shape} | similarity same class {K[same & off].mean():.3f} | different class {K[~same].mean():.3f}"
          f" | alignment {alignment(K, y):.3f}")
    np.savez(config.OUT_DIR / f"quantum_kernel_{window_sec}s.npz", K=K, y=y, subject=subj)

    print("\nEffect of the encoding settings (alignment: higher = kernel matches the labels better;")
    print("mean similarity near 0 = too sharp, near 1 = too flat):")
    print(f"{'layers':>7s}{'angle scale':>13s}{'mean similarity':>17s}{'alignment':>11s}")
    for reps in (1, 2):
        for sc in (0.25, 0.5, 1.0):
            Ks = kernel(*(2 * [encode(to_angles(X, X, sc)[0], make_feature_map(n_q, reps))]))
            print(f"{reps:7d}{sc:13.2f}{Ks[off].mean():17.3f}{alignment(Ks, y):11.3f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    o = np.argsort(y, kind="stable")
    plt.figure(figsize=(6, 5))
    plt.imshow(K[o][:, o], cmap="viridis")
    plt.colorbar(label="quantum similarity")
    plt.title("Quantum kernel (healthy windows first, then schizophrenia)")
    plt.tight_layout()
    plt.savefig(config.OUT_DIR / f"quantum_kernel_{window_sec}s.png", dpi=120)
    print(f"\nsaved quantum_kernel_{window_sec}s.npz, quantum_kernel_{window_sec}s.png, zz_feature_map_{window_sec}s.png")
    return K, y
