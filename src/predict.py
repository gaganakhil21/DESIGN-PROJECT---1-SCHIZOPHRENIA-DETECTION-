"""
SCREEN ONE .edf FILE  (used by the dashboard's upload box, or from the command line:  python screen_edf.py path/to/file.edf)
  1. same preprocessing as stage 1   (filter 0.1-40 Hz, cut windows, drop flat / spiking windows)
  2. entropies of the selected channels for up to `max_windows` windows spread over the recording
  3. the same 6 features the models were trained on, scaled the same way
  4. every trained model votes on every window; more than half the windows flagged -> "schizophrenia pattern: YES"
Research prototype, NOT a diagnostic tool.
"""
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from joblib import Parallel, delayed
from sklearn.svm import SVC
import config
from src.preprocess import epoch_file, bad_window_mask
from src.entropy import window_features
from src import quantum as Q


def load_models(window_sec=None, demo=False):
    w = window_sec or config.WINDOW_SEC
    tag = "_demo" if demo else ""
    bundle = joblib.load(config.OUT_DIR / f"model_{w}s{tag}.joblib")
    vqc_file = config.OUT_DIR / f"model_vqc_{w}s{tag}.joblib"
    bundle["vqc"] = joblib.load(vqc_file) if vqc_file.exists() else None
    bundle["channels"] = json.load(open(config.OUT_DIR / f"selected_channels_{w}s.json"))
    return bundle


def models_without(subject, window_sec=None):
    """Retrain the final models on the other 27 subjects (about 10-15 s), so `subject`'s recording is genuinely unseen."""
    from src.classify import load, fit_final
    w = window_sec or config.WINDOW_SEC
    df_all, feats = load(w)
    df_all = df_all[df_all.subject != subject].reset_index(drop=True)
    b = fit_final(df_all, Q.subset(df_all), feats, config.REDUCTION, config.N_FEATURES)
    b["window_sec"], b["excluded"] = w, subject
    b["channels"] = json.load(open(config.OUT_DIR / f"selected_channels_{w}s.json"))
    from src.vqc import VQC
    v = VQC(config.N_FEATURES).fit(b["q_train_states"], b["q_train_y"])
    b["vqc"] = dict(theta=v.theta, reps=config.VQC_REPS)
    return b


def best_model_name(window_sec, method):
    """Model with the best leave-one-subject-out subject accuracy (from stages 6 / 7)."""
    rows = []
    for f in (config.OUT_DIR / f"loso_summary_{window_sec}s_{method}.csv", config.OUT_DIR / f"loso_summary_{window_sec}s_vqc.csv"):
        if f.exists():
            rows.append(pd.read_csv(f))
    if not rows:
        return "SVM (all windows)"
    s = pd.concat(rows)
    s = s[~s.model.str.contains("same windows|all features")]           # only models that are actually stored in the final bundle
    top = s.subject_acc.max()
    close = s[s.subject_acc >= top - 3.6]                              # within one person of the best = a tie (one person = 3.6 points)
    if "QSVM" in set(close.model):                                      # on a tie, the quantum model is the default (it can be changed in the dashboard)
        return "QSVM"
    return s.sort_values(["subject_acc", "window_acc"], ascending=False).model.iloc[0]


def prepare(bundle, F):
    """raw 27 entropy features (n, 27) -> the scaled features the models use (n, k)"""
    A = np.where(np.isnan(F), bundle["med"], F)
    return ((A - bundle["mean"]) / bundle["scale"])[:, bundle["keep"]]


def predict_windows(bundle, F):
    """-> dict model name -> 0/1 prediction per window"""
    X = prepare(bundle, F)
    out = {"SVM (all windows)": bundle["svm"].predict(X), "Random Forest (all windows)": bundle["rf"].predict(X)}
    ang = np.clip((X - bundle["lo"]) / (bundle["hi"] - bundle["lo"] + 1e-12), 0, 1) * np.pi * bundle["angle_scale"]
    fmap = Q.make_feature_map(X.shape[1], bundle["reps"], bundle["entanglement"])
    S = Q.encode(ang, fmap)
    out["QSVM"] = bundle["qsvm"].predict(Q.kernel(S, bundle["q_train_states"]))
    if bundle.get("vqc"):
        from src.vqc import VQC
        v = VQC(X.shape[1], bundle["vqc"]["reps"])
        v.theta = bundle["vqc"]["theta"]
        out["VQC"] = v.predict(S)
    return {k: np.asarray(v).astype(int) for k, v in out.items()}


def screen(path, bundle=None, max_windows=20, n_jobs=None, progress=None):
    say = progress or (lambda *_: None)
    bundle = bundle or load_models()
    w = bundle["window_sec"]
    say("Reading and filtering the recording ...")
    try:
        X = epoch_file(path, w)
    except Exception as e:
        raise ValueError(f"Could not read this file as a 19-channel EEG recording with the standard 10-20 channel names ({e})")
    flat, spike = bad_window_mask(X)
    keep = np.where(~(flat | spike))[0]
    if len(keep) == 0:
        raise ValueError("Every window in this recording was flat or full of spikes, so nothing could be analysed.")
    picks = keep[np.linspace(0, len(keep) - 1, min(max_windows, len(keep))).round().astype(int)]
    cols = [config.CHANNELS.index(c) for c in bundle["channels"]]
    say(f"{len(X)} windows cut, {len(keep)} clean. Computing entropies for {len(picks)} of them ...")
    F = np.array(Parallel(n_jobs=n_jobs or config.N_JOBS)(delayed(window_features)(X[i][cols]) for i in picks))
    names = [f"{e}_{c}" for e in ("perm", "sample", "fuzzy") for c in bundle["channels"]]
    F = pd.DataFrame(F, columns=names)
    if any(n not in names for n in bundle["all_feature_names"]):                    # model was trained with band power + connectivity too (stage 3b)
        from src.spectral import window_features as spectral_features
        sp = Parallel(n_jobs=n_jobs or config.N_JOBS)(delayed(spectral_features)(X[i][cols], bundle["channels"]) for i in picks)
        F = pd.concat([F, pd.DataFrame([v for v, _ in sp], columns=sp[0][1])], axis=1)
    F = F[bundle["all_feature_names"]].values                                      # same column order as training
    say("Running the models ...")
    preds = predict_windows(bundle, F)
    verdicts = {m: dict(flagged=float(p.mean()), yes=bool(p.mean() > 0.5)) for m, p in preds.items()}
    best = best_model_name(w, bundle["method"])
    best = best if best in verdicts else "SVM (all windows)"
    stem = Path(str(path)).stem
    ts = bundle.get("train_subjects")
    in_training = (stem in ts) if ts is not None else bool(re.fullmatch(r"[sh]\d{2}", stem))   # was this recording used to train this model?
    return dict(in_training=in_training, excluded=bundle.get("excluded"), window_sec=w, n_windows=len(X), n_clean=len(keep), n_flat=int(flat.sum()), n_spike=int(spike.sum()),
                picks=picks, windows=X[picks], channels_all=config.CHANNELS, channels_selected=bundle["channels"],
                entropy=pd.DataFrame(F, columns=bundle["all_feature_names"]).assign(window=picks),
                features_used=bundle["feature_names"], preds=preds, verdicts=verdicts, best_model=best,
                answer=verdicts[best]["yes"], flagged=verdicts[best]["flagged"])
