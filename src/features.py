"""
STAGE 4 - FEATURE SELECTION / REDUCTION
27 entropy features (9 channels x 3 entropies) are too many for a quantum circuit (1 qubit per feature),
and many are near-copies of each other.  Three ways to cut them down to N_FEATURES:
  mRMR    : pick features that tell the groups apart (relevance) but are not copies of ones already picked (redundancy)
  ReliefF : score a feature high if it is similar to the nearest windows of the SAME group and different from the OTHER group
  PCA     : not a selection - blend all 27 features into N_FEATURES new combined features (keeps information from all of them)
`reduce()` is written so that later stages can call it INSIDE every leave-one-subject-out round,
using only the training subjects, so the test subject never influences the choice.
"""
import json
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import StandardScaler
import config


def meta_columns():
    return ("subject", "label", "window")


def feature_file(window_sec):
    """entropy_features_*.csv (stage 3) or all_features_*.csv (stage 3 + 3b), chosen by config.FEATURE_SET"""
    name = "entropy_features" if config.FEATURE_SET == "entropy" else "all_features"
    return config.OUT_DIR / f"{name}_{window_sec}s.csv"


def load_table(window_sec):
    f = feature_file(window_sec)
    if not f.exists():
        raise SystemExit(f"{f.name} not found. Run stage 3 (entropy)" + (" and stage 3b (band power + connectivity)" if config.FEATURE_SET != "entropy" else "") + " first.")
    df = pd.read_csv(f)
    return df, [c for c in df.columns if c not in meta_columns()]


def mrmr(X, y, k):
    rel = mutual_info_classif(X, y, random_state=0)
    corr = np.nan_to_num(np.abs(np.corrcoef(X, rowvar=False)))
    chosen = [int(np.argmax(rel))]
    while len(chosen) < k:
        rest = [j for j in range(X.shape[1]) if j not in chosen]
        score = [rel[j] - corr[j, chosen].mean() * rel.mean() for j in rest]       # relevance - redundancy
        chosen.append(rest[int(np.argmax(score))])
    return chosen, rel


def relieff_weights(X, y, k_nn=10, max_n=1000, seed=0):
    if len(X) > max_n:                                                              # O(n^2): rank on a sample
        keep = np.random.RandomState(seed).choice(len(X), max_n, replace=False)
        X, y = X[keep], y[keep]
    n, p = X.shape
    w = np.zeros(p)
    for i0 in range(0, n, 250):
        sl = slice(i0, min(i0 + 250, n))
        D = np.abs(X[sl, None, :] - X[None, :, :]).sum(-1)
        for r, i in enumerate(range(sl.start, sl.stop)):
            D[r, i] = np.inf
            same, other = np.where(y == y[i])[0], np.where(y != y[i])[0]
            hit = same[np.argsort(D[r, same])[:k_nn]]
            miss = other[np.argsort(D[r, other])[:k_nn]]
            w += np.abs(X[i] - X[miss]).mean(0) - np.abs(X[i] - X[hit]).mean(0)
    return w / n


def reduce(Xtr, ytr, Xte, method=None, k=None):
    """Fit on TRAIN only, apply to TRAIN and TEST. Returns (Xtr_new, Xte_new, kept_description)."""
    method, k = method or config.REDUCTION, k or config.N_FEATURES
    med = np.nanmedian(Xtr, axis=0)
    Xtr, Xte = np.where(np.isnan(Xtr), med, Xtr), np.where(np.isnan(Xte), med, Xte)
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    if method == "none" or k >= Xtr.shape[1]:
        return Xtr, Xte, list(range(Xtr.shape[1]))
    if method == "mrmr":
        keep, _ = mrmr(Xtr, ytr, k)
    elif method == "relieff":
        keep = list(np.argsort(-relieff_weights(Xtr, ytr))[:k])
    elif method == "pca":
        pca = PCA(k, random_state=0).fit(Xtr)
        A, B = pca.transform(Xtr), pca.transform(Xte)
        sc2 = StandardScaler().fit(A)
        return sc2.transform(A), sc2.transform(B), [f"PC{i + 1}" for i in range(k)]
    else:
        raise ValueError(method)
    return Xtr[:, keep], Xte[:, keep], keep


def run(window_sec=None):
    window_sec = window_sec or config.WINDOW_SEC
    k = config.N_FEATURES
    df, feats = load_table(window_sec)
    X = df[feats].fillna(df[feats].median()).values
    X = StandardScaler().fit_transform(X)
    y = df["label"].values

    keep_m, mi = mrmr(X, y, k)
    rw = relieff_weights(X, y)
    keep_r = list(np.argsort(-rw)[:k])
    pca = PCA(min(len(feats), 12), random_state=0).fit(X)

    print(f"Window {window_sec} s | {len(df)} windows | {len(feats)} features -> {k}\n")
    print("mRMR    picks:", [feats[i] for i in keep_m])
    print("ReliefF picks:", [feats[i] for i in keep_r])
    both = sorted(set(keep_m) & set(keep_r))
    print("picked by BOTH:", [feats[i] for i in both] or "none")
    print(f"\nPCA: first {k} components hold {pca.explained_variance_ratio_[:k].sum() * 100:.0f}% of the information in the {len(feats)} features\n")
    print(f"{'feature':14s}{'relevance(MI)':>15s}{'ReliefF':>10s}")
    for j in np.argsort(-mi):
        print(f"{feats[j]:14s}{mi[j]:15.4f}{rw[j]:10.4f}")

    json.dump({"mrmr": [feats[i] for i in keep_m], "relieff": [feats[i] for i in keep_r], "k": k},
              open(config.OUT_DIR / f"selected_features_{window_sec}s.json", "w"))
    pd.DataFrame({"feature": feats, "mutual_info": mi, "relieff": rw,
                  "mrmr_selected": [i in keep_m for i in range(len(feats))],
                  "relieff_selected": [i in keep_r for i in range(len(feats))]}
                 ).sort_values("mutual_info", ascending=False).round(5).to_csv(
        config.OUT_DIR / f"feature_ranking_{window_sec}s.csv", index=False)
    pd.DataFrame({"component": [f"PC{i + 1}" for i in range(len(pca.explained_variance_ratio_))],
                  "explained_variance": pca.explained_variance_ratio_}).round(4).to_csv(
        config.OUT_DIR / f"pca_variance_{window_sec}s.csv", index=False)
    return feats, mi, rw, keep_m, keep_r, pca
