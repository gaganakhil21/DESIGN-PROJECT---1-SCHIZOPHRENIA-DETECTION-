"""
STAGE 6 - CLASSIFICATION, validated leave-one-subject-out (LOSO)
Models compared (all see exactly the same train / test subjects):
  QSVM                  : SVM that uses the quantum kernel from stage 5      (Q_PER_SUBJECT windows per subject)
  SVM  (same windows)   : ordinary RBF-kernel SVM on the same windows        <- the fair comparison for QSVM
  Random Forest (same)  : 200 trees, same windows
  SVM / RF (all windows): the classical models again, given every window we have
  SVM / RF (all features): the same, but with no feature reduction (every feature, not just the 6 qubits)
Round k: hold out subject k completely, learn feature selection + scaling + model on the other 27, then predict subject k.
Subject answer = majority vote of that subject's windows (more than half flagged -> schizophrenia).
Also here: a "leaky" random-window split, to show how a wrong validation inflates accuracy, and the final model trained on
all 28 subjects (saved for the dashboard's .edf screening).
"""
import time
import numpy as np
import pandas as pd
import joblib
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
import config
from src.features import reduce, meta_columns, load_table
from src import quantum as Q


# ------------------------------------------------------------------ helpers
def load(window_sec):
    return load_table(window_sec)


def make_models():
    return {
        "SVM": lambda: SVC(kernel="rbf", C=config.SVM_C, gamma="scale"),
        "Random Forest": lambda: RandomForestClassifier(config.RF_TREES, random_state=0, n_jobs=-1),
    }


def one_row(model, sid, y_true, pred):
    return dict(model=model, subject=sid, true=int(y_true), n_windows=len(pred),
                window_acc=float((pred == y_true).mean()), frac_pred_SZ=float(pred.mean()),
                subject_pred=int(pred.mean() > 0.5))


def summarize(res):
    rows = []
    for m, g in res.groupby("model", sort=False):
        sz, hc = g[g.true == 1], g[g.true == 0]
        rows.append(dict(model=m, window_acc=round(g.window_acc.mean() * 100, 1),
                         subject_acc=round((g.subject_pred == g.true).mean() * 100, 1),
                         sensitivity=round((sz.subject_pred == 1).mean() * 100, 1),
                         specificity=round((hc.subject_pred == 0).mean() * 100, 1),
                         subjects_correct=f"{int((g.subject_pred == g.true).sum())}/{len(g)}"))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ LOSO
def loso(df_all, df_sub, feats, method, k, log=print):
    """df_sub: the Q_PER_SUBJECT-windows-per-subject table (used by the quantum model and the 'same windows' baselines)."""
    fmap = Q.make_feature_map(k)
    rows, t0 = [], time.time()
    subjects = sorted(df_sub.subject.unique())
    for n, s in enumerate(subjects, 1):
        tr, te = df_sub[df_sub.subject != s], df_sub[df_sub.subject == s]
        ytr, yte = tr.label.values, te.label.values
        Xtr, Xte, _ = reduce(tr[feats].values, ytr, te[feats].values, method, k)

        # --- quantum kernel SVM
        Atr, Ate = Q.to_angles(Xtr, Xte)
        Str, Ste = Q.encode(Atr, fmap), Q.encode(Ate, fmap)
        qsvm = SVC(kernel="precomputed", C=config.SVM_C).fit(Q.kernel(Str, Str), ytr)
        rows.append(one_row("QSVM", s, yte[0], qsvm.predict(Q.kernel(Ste, Str))))

        # --- classical models, same windows
        for name, mk in make_models().items():
            rows.append(one_row(f"{name} (same windows)", s, yte[0], mk().fit(Xtr, ytr).predict(Xte)))

        # --- classical models, every window
        tr_a, te_a = df_all[df_all.subject != s], df_all[df_all.subject == s]
        Xa, Xb, _ = reduce(tr_a[feats].values, tr_a.label.values, te_a[feats].values, method, k)
        for name, mk in make_models().items():
            rows.append(one_row(f"{name} (all windows)", s, te_a.label.values[0], mk().fit(Xa, tr_a.label.values).predict(Xb)))
        # --- classical models again, with ALL features (no reduction): shows what the 6-qubit limit costs
        Xf, Xg, _ = reduce(tr_a[feats].values, tr_a.label.values, te_a[feats].values, "none", len(feats))
        for name, mk in make_models().items():
            rows.append(one_row(f"{name} (all features)", s, te_a.label.values[0], mk().fit(Xf, tr_a.label.values).predict(Xg)))
        r = rows[-7:]
        log(f"  [{n:2d}/{len(subjects)}] held out {s}: " + " | ".join(f"{x['model'].replace('Random Forest','RF').replace(' (same windows)','-s').replace(' (all windows)','-a').replace(' (all features)','-f')} {x['window_acc']:.2f}" for x in r)
            + f" | {time.time() - t0:.0f}s")
    return pd.DataFrame(rows)


def leakage_check(df_sub, feats, method, k):
    """(SVM, every window) Random 5-fold split of WINDOWS (a subject's windows end up in train AND test) - the wrong way, shown for comparison."""
    y = df_sub.label.values
    accs = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(df_sub, y):
        Xtr, Xte, _ = reduce(df_sub[feats].values[tr], y[tr], df_sub[feats].values[te], method, k)
        accs.append((SVC(C=config.SVM_C).fit(Xtr, y[tr]).predict(Xte) == y[te]).mean())
    return round(float(np.mean(accs)) * 100, 1)


# ------------------------------------------------------------------ final model for the dashboard
def fit_final(df_all, df_sub, feats, method, k):
    """Train on all 28 subjects. Supports mrmr / relieff (pca falls back to relieff)."""
    method = method if method in ("mrmr", "relieff") else "relieff"
    X, y = df_all[feats].values, df_all.label.values
    _, _, keep = reduce(X, y, X[:1], method, k)
    med = np.nanmedian(X, axis=0)
    Xf = np.where(np.isnan(X), med, X)
    mean, scale = Xf.mean(0), Xf.std(0) + 1e-12
    def prep(A):                                          # raw 27 features -> the k scaled features the models use
        A = np.where(np.isnan(A), med, A)
        return ((A - mean) / scale)[:, keep]
    Xall = prep(X)
    Xs = prep(df_sub[feats].values)
    ys = df_sub.label.values
    fmap = Q.make_feature_map(k)
    As, _ = Q.to_angles(Xs, Xs)
    lo, hi = Xs.min(0), Xs.max(0)
    Ss = Q.encode(As, fmap)
    bundle = dict(window_sec=None, method=method, k=k, feature_names=[feats[i] for i in keep], all_feature_names=feats,
                  keep=keep, med=med, mean=mean, scale=scale, lo=lo, hi=hi,
                  svm=SVC(C=config.SVM_C, gamma="scale").fit(Xall, y),
                  rf=RandomForestClassifier(config.RF_TREES, random_state=0, n_jobs=-1).fit(Xall, y),
                  qsvm=SVC(kernel="precomputed", C=config.SVM_C).fit(Q.kernel(Ss, Ss), ys),
                  q_train_states=Ss, q_train_y=ys, train_subjects=sorted(df_all.subject.unique()), angle_scale=config.ANGLE_SCALE, reps=config.FEATURE_MAP_REPS,
                  entanglement=config.ENTANGLEMENT)
    return bundle


def run(window_sec=None, methods=None):
    window_sec = window_sec or config.WINDOW_SEC
    methods = methods or [config.REDUCTION]
    k = config.N_FEATURES
    df_all, feats = load(window_sec)
    df_sub = Q.subset(df_all)
    print(f"Window {window_sec} s | {df_all.subject.nunique()} subjects | {len(df_all)} windows total, {len(df_sub)} used by the quantum model | {k} features/qubits\n")
    leak = leakage_check(df_all, feats, methods[0], k)
    allsum = []
    for m in methods:
        print(f"=== feature selection: {m} (redone inside every round, on the training subjects only) ===")
        res = loso(df_all, df_sub, feats, m, k)
        res.to_csv(config.OUT_DIR / f"loso_results_{window_sec}s_{m}.csv", index=False)
        s = summarize(res)
        s.insert(0, "reduction", m)
        s.to_csv(config.OUT_DIR / f"loso_summary_{window_sec}s_{m}.csv", index=False)
        allsum.append(s)
        print("\n" + s.drop(columns="reduction").to_string(index=False) + "\n")
    allsum = pd.concat(allsum)
    allsum.to_csv(config.OUT_DIR / f"loso_summary_{window_sec}s_all.csv", index=False)
    pd.DataFrame([dict(check="random window split (wrong: leaks subjects)", accuracy=leak),
                  dict(check="leave-one-subject-out (right)", accuracy=float(allsum[allsum.model == "SVM (all windows)"].window_acc.iloc[0]))]
                 ).to_csv(config.OUT_DIR / f"leakage_{window_sec}s.csv", index=False)
    print(f"Leakage check (SVM): random window split {leak}% vs leave-one-subject-out "
          f"{float(allsum[allsum.model == 'SVM (all windows)'].window_acc.iloc[0])}%  <- why 90+ papers can be misleading")

    bundle = fit_final(df_all, df_sub, feats, config.REDUCTION, k)
    bundle["window_sec"] = window_sec
    joblib.dump(bundle, config.OUT_DIR / f"model_{window_sec}s.joblib")
    print(f"\nSaved final model (trained on all 28 subjects) -> model_{window_sec}s.joblib")
    print("features / qubits:", bundle["feature_names"])
    return allsum
