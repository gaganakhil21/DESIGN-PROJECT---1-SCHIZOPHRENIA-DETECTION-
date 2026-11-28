"""
STAGE 7 - VQC (variational quantum classifier), validated leave-one-subject-out
Circuit for every window:
   ZZ feature map (writes the 6 features into 6 qubits, same as stage 5)
   -> RealAmplitudes (trainable rotation angles + entanglement)       <- this is the part that LEARNS
   -> measure all qubits; the PARITY of the measured bits is the answer (even = healthy, odd = schizophrenia)
Training tunes the angles with COBYLA to lower the cross-entropy on the training subjects.
Unlike the QSVM (fixed kernel + SVM), here the quantum circuit itself is trained.
Exact simulation, so no shot noise. The feature-map part does not depend on the angles, so it is computed once per round
and only the small trainable part is re-evaluated at every optimiser step (that is what keeps 28 rounds fast).
"""
import time
import numpy as np
import pandas as pd
import joblib
from scipy.optimize import minimize
from qiskit.circuit.library import RealAmplitudes
from qiskit.quantum_info import Operator
import config
from src.features import reduce
from src.classify import load, one_row, summarize
from src import quantum as Q


class VQC:
    def __init__(self, n_qubits, reps=None):
        self.ansatz = RealAmplitudes(n_qubits, reps=reps or config.VQC_REPS, entanglement="linear")
        self.n_params = self.ansatz.num_parameters
        self.parity = np.array([bin(i).count("1") % 2 for i in range(2 ** n_qubits)])
        self.theta = None

    def prob_sz(self, theta, S):
        U = Operator(self.ansatz.assign_parameters(theta)).data
        p = np.abs(S @ U.T) ** 2
        return np.clip(p[:, self.parity == 1].sum(1), 1e-9, 1 - 1e-9)

    def fit(self, S, y, seed=0, maxiter=None, restarts=None):
        """COBYLA from several random starting angles; keep the run with the lowest TRAINING loss (the test person is never used)."""
        def loss(th):
            p = self.prob_sz(th, S)
            return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        best = None
        for r in range(restarts or config.VQC_RESTARTS):
            th0 = np.random.RandomState(seed + r).uniform(0, 2 * np.pi, self.n_params)
            res = minimize(loss, th0, method="COBYLA", options={"maxiter": maxiter or config.VQC_MAXITER})
            if best is None or res.fun < best.fun:
                best = res
        self.theta = best.x
        return self

    def predict_proba(self, S):
        return self.prob_sz(self.theta, S)

    def predict(self, S):
        return (self.predict_proba(S) >= 0.5).astype(int)


def run(window_sec=None):
    window_sec = window_sec or config.WINDOW_SEC
    k, method = config.N_FEATURES, config.REDUCTION
    df_all, feats = load(window_sec)
    df = Q.subset(df_all)
    fmap = Q.make_feature_map(k)
    probe = VQC(k)
    print(f"Window {window_sec} s | VQC: {k} qubits, {probe.n_params} trainable angles | {len(df)} windows "
          f"({config.Q_PER_SUBJECT}/subject) | feature selection: {method} inside every round\n")
    try:
        probe.ansatz.decompose().draw(output="mpl", fold=40, filename=str(config.OUT_DIR / f"vqc_ansatz_{window_sec}s.png"))
    except Exception:
        pass

    rows, t0 = [], time.time()
    subjects = sorted(df.subject.unique())
    for n, s in enumerate(subjects, 1):
        tr, te = df[df.subject != s], df[df.subject == s]
        ytr, yte = tr.label.values, te.label.values
        Xtr, Xte, _ = reduce(tr[feats].values, ytr, te[feats].values, method, k)
        Atr, Ate = Q.to_angles(Xtr, Xte)
        Str, Ste = Q.encode(Atr, fmap), Q.encode(Ate, fmap)
        model = VQC(k).fit(Str, ytr)
        r = one_row("VQC", s, yte[0], model.predict(Ste))
        r["train_acc"] = float((model.predict(Str) == ytr).mean())
        rows.append(r)
        print(f"  [{n:2d}/{len(subjects)}] held out {s}: window acc {r['window_acc']:.2f} (training acc {r['train_acc']:.2f}) | {time.time() - t0:.0f}s", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(config.OUT_DIR / f"loso_results_{window_sec}s_vqc.csv", index=False)
    summ = summarize(res)
    summ.to_csv(config.OUT_DIR / f"loso_summary_{window_sec}s_vqc.csv", index=False)
    print("\n" + summ.to_string(index=False))
    print(f"mean training accuracy {res.train_acc.mean() * 100:.1f}%  vs held-out window accuracy {res.window_acc.mean() * 100:.1f}%"
          "  (a big gap = the circuit memorises the training subjects)")

    # final circuit trained on all 28 subjects, for the dashboard
    bundle = joblib.load(config.OUT_DIR / f"model_{window_sec}s.joblib")
    final = VQC(k).fit(bundle["q_train_states"], bundle["q_train_y"])
    joblib.dump(dict(theta=final.theta, reps=config.VQC_REPS), config.OUT_DIR / f"model_vqc_{window_sec}s.joblib")
    print(f"\nSaved final VQC angles -> model_vqc_{window_sec}s.joblib")
    return summ
