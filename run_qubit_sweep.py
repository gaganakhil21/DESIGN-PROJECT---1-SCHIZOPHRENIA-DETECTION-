"""Does the QSVM improve with more qubits and more windows per person?   Strict leave-one-subject-out:
feature selection (ReliefF), scaling and the SVM are all fitted on the 27 training people only.
Run:  python run_qubit_sweep.py                 (default: 6 8 10 12 qubits x 25 50 windows per person)
      python run_qubit_sweep.py 8 10 -- 50      (qubits 8 and 10, 50 windows per person)"""
import sys
import time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.svm import SVC
import config
import src.quantum as Q
from src.features import reduce, load_table
from src.classify import one_row, summarize

W = config.WINDOW_SEC


def fold(df_sub, feats, s, k, method="relieff"):
    fmap = Q.make_feature_map(k)
    tr, te = df_sub[df_sub.subject != s], df_sub[df_sub.subject == s]
    ytr, yte = tr.label.values, te.label.values
    Xtr, Xte, _ = reduce(tr[feats].values, ytr, te[feats].values, method, k)
    Atr, Ate = Q.to_angles(Xtr, Xte)
    Str, Ste = Q.encode(Atr, fmap), Q.encode(Ate, fmap)
    q = SVC(kernel="precomputed", C=config.SVM_C).fit(Q.kernel(Str, Str), ytr)
    c = SVC(kernel="rbf", C=config.SVM_C, gamma="scale").fit(Xtr, ytr)
    return [one_row("QSVM", s, yte[0], q.predict(Q.kernel(Ste, Str))), one_row("SVM (same windows)", s, yte[0], c.predict(Xte))]


if __name__ == "__main__":
    a = sys.argv[1:]
    ks = [int(x) for x in a[:a.index("--")]] if "--" in a else [6, 8, 10, 12]
    pers = [int(x) for x in a[a.index("--") + 1:]] if "--" in a else [25, 50]
    df, feats = load_table(W)
    out = []
    for per in pers:
        sub = Q.subset(df, per)
        subjects = sorted(sub.subject.unique())
        for k in ks:
            t0 = time.time()
            rows = sum(Parallel(n_jobs=2)(delayed(fold)(sub, feats, s, k) for s in subjects), [])
            S = summarize(pd.DataFrame(rows))
            S.insert(0, "windows_per_person", per); S.insert(0, "qubits", k)
            out.append(S)
            print(f"qubits {k:2d} | {per} windows/person | " + " | ".join(f"{r.model} {r.subject_acc:.1f}% (win {r.window_acc:.1f})" for r in S.itertuples()) + f" | {time.time() - t0:.0f}s", flush=True)
            pd.concat(out).to_csv(config.OUT_DIR / f"qubit_sweep_{W}s.csv", index=False)
