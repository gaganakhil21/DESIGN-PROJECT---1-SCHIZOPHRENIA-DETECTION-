"""
Dashboard v2 for: Early Schizophrenia Detection from Resting-State EEG (quantum entropy features + quantum machine learning)
Run:   python -m streamlit run app.py
Everything shown comes from the files the pipeline stages saved in outputs/ (nothing is made up).
"""
import json
import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
import matplotlib.pyplot as plt

import config
from src import report as R
from src import ui

matplotlib.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                            "axes.titleweight": "bold", "axes.titlesize": 11, "figure.facecolor": "none", "axes.facecolor": "none"})
W = config.WINDOW_SEC
OUT = config.OUT_DIR
INK, SOFT, LINE = ui.INK, ui.SOFT, ui.LINE
BLUE, ORANGE, GREEN, RED = ui.BLUE, ui.ORANGE, ui.GREEN, ui.RED    # blue = healthy, orange = schizophrenia
ui.mpl_dark()

st.set_page_config(page_title="EEG Schizophrenia Screening", page_icon="🧠", layout="wide", initial_sidebar_state="expanded")
st.markdown(ui.CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------ cached loaders
@st.cache_data
def csv(name, sub=""):
    p = OUT / sub / name
    return pd.read_csv(p) if p.exists() else None


def has(name):
    return (OUT / name).exists()


@st.cache_resource
def models():
    from src.predict import load_models
    return load_models(W)


@st.cache_resource(show_spinner=False)
def models_unseen(subject):
    from src.predict import models_without
    return models_without(subject, W)


@st.cache_data(show_spinner=False)
def screen_cached(data, name, max_windows, exclude=None):
    from src.predict import screen
    tmp = Path(tempfile.mkdtemp()) / name
    tmp.write_bytes(data)
    return screen(tmp, bundle=models_unseen(exclude) if exclude else models(), max_windows=max_windows)


@st.cache_data(show_spinner="Reading recording ...")
def epochs_of(path):
    from src.preprocess import epoch_file, bad_window_mask
    X = epoch_file(Path(path), W)
    flat, spike = bad_window_mask(X)
    return X, flat | spike


def fig_show(fig):
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def need(stage, cmd):
    st.info(f"Not available yet: run **{stage}** (`{cmd}`) and refresh this page.")


def stack_plot(win, chans, sel, t0, title):
    n = win.shape[1]
    step = max(80.0, float(np.percentile(np.abs(win - win.mean(1, keepdims=True)), 99)) * 1.6)
    fig, ax = plt.subplots(figsize=(11, 0.32 * len(chans) + 1.1))
    for i, c in enumerate(chans):
        s = c in sel
        ax.plot(np.arange(n) / 250 + t0, win[i] - win[i].mean() - i * step, color=ORANGE if s else "#8793A5", lw=1.0 if s else 0.7)
        ax.text(t0 - 0.01 * n / 250, -i * step, c, ha="right", va="center", fontsize=9, color=ORANGE if s else SOFT, fontweight="bold" if s else "normal")
    ax.set_yticks([]); ax.set_xlim(t0, t0 + n / 250); ax.set_xlabel("time in recording (s)")
    ax.spines["left"].set_visible(False)
    ax.set_title(title, loc="left")
    fig.tight_layout()
    return fig


def stat(v, l, **kw):
    return ui.stat(v, l, **kw)


# ------------------------------------------------------------------ sidebar
avail = [m for m in R.DISPLAY]
try:
    from src.predict import best_model_name
    default_model = best_model_name(W, config.REDUCTION)
except Exception:
    default_model = "SVM (all windows)"
default_model = default_model if default_model in avail else avail[0]
with st.sidebar:
    st.markdown("### 🧠 EEG screening")
    st.caption("Research prototype · design project")
    primary = st.selectbox("Model used for the result", avail, index=avail.index(default_model), format_func=lambda m: R.DISPLAY[m],
                           help="Default = the model with the best leave-one-subject-out subject accuracy. The others are always shown as a cross-check.")
    pf = R.perf(primary, W)
    if pf is not None:
        st.markdown("**Tested on unseen people**")
        st.markdown("<div style='display:flex;gap:8px'>" + "".join(
            f"<div class='stat' style='flex:1;padding:8px 10px'><div class='v' style='font-size:22px'>{v}</div><div class='l'>{l}</div></div>"
            for v, l in ((f"{pf.subject_acc:.0f}%", "accuracy"), (f"{pf.sensitivity:.0f}%", "sensitivity"), (f"{pf.specificity:.0f}%", "specificity"))) + "</div>", unsafe_allow_html=True)
        st.caption(f"{pf.subjects_correct.split('/')[0]} of 28 people classified correctly, each tested while left out of training. Chance = 50%. One person = 3.6 points.")
    nwin = st.slider("Windows to analyse", 5, 40, 20, step=5, help="Spread evenly over the recording (about 1 s each). More = steadier answer, slower.")
    st.divider()
    st.caption("Data: RepOD “EEG in schizophrenia”, 14 patients + 14 healthy, 19 channels, 250 Hz, eyes closed. "
               "Not a medical device; it cannot replace a clinician.")

# ------------------------------------------------------------------ hero
st.markdown(ui.hero(
    [f"{config.N_CHANNELS} of 19 channels", f"{W} s windows", "3 entropies", f"{config.N_FEATURES} features → {config.N_FEATURES} qubits",
     "QSVM · VQC vs SVM · RF", "leave-one-subject-out validation"],
    "Early schizophrenia screening from <span>resting-state EEG</span>",
    "Quantum entropy features and quantum machine learning on short eyes-closed recordings. The result is graded, with its uncertainty, never a bare yes/no."), unsafe_allow_html=True)

T = st.tabs(["🩺 Screening", "📈 Signal & features", "⚛️ Quantum model", "✅ Validation"])

# ================================================================== SCREENING
with T[0]:
    if not has(f"model_{W}s.joblib"):
        need("Stage 6", "python run_stage6_classify.py")
    else:
        bundle = models()
        data_files = sorted(config.DATA_DIR.glob("*.edf")) if config.DATA_DIR.exists() else []
        c1, c2 = st.columns([5, 2], vertical_alignment="bottom")
        with c1:
            mode = st.radio("Recording", ["Upload an .edf file", "Pick one from the data folder"], horizontal=True, label_visibility="collapsed")
            up, pick = None, None
            if mode.startswith("Upload"):
                up = st.file_uploader("EDF recording: 19 channels, standard 10-20 names, eyes-closed resting state", type=["edf"])
            else:
                pick = st.selectbox("Recording", data_files, format_func=lambda p: p.name) if data_files else None
                if not data_files:
                    st.warning("No .edf files in the data folder.")
        cur = up.name if up is not None else (pick.name if pick is not None else "")
        sid = Path(cur).stem if re.fullmatch(r"[sh]\d{2}", Path(cur).stem) else None
        with c2:
            unseen = False
            if sid:
                unseen = st.checkbox(f"Treat {sid} as unseen", value=True,
                                     help=f"Retrains the models without {sid} first (about 15 s, once). Without this the final model has already seen the recording and is over-confident.")
            go = st.button("Run screening", type="primary", width="stretch", disabled=(up is None and pick is None))
        if go:
            data, name = (up.getvalue(), up.name) if up is not None else (pick.read_bytes(), pick.name)
            with st.spinner("Filtering, cutting windows, computing entropies and running the models (20–40 s) ..."):
                try:
                    st.session_state["res"] = screen_cached(data, name, nwin, sid if unseen else None)
                    st.session_state["res_name"] = name
                except ValueError as e:
                    st.session_state.pop("res", None)
                    st.error(str(e))

        r = st.session_state.get("res")
        # ---------------------------------------------------------- empty state: show how it works
        if r is None:
            st.markdown("#### How a recording is screened")
            steps = [("1", "Clean", f"0.1–40 Hz filter, cut into {W} s windows, drop flat or spiking ones", "#6aa3ff"),
                     ("2", "Channels", f"keep the {config.N_CHANNELS} channels that separated the groups best", "#3dd6b0"),
                     ("3", "Entropy", "permutation, sample and fuzzy entropy per channel", "#9b8cff"),
                     ("4", "Select", f"ReliefF keeps {config.N_FEATURES} features, one per qubit", "#ff9b54"),
                     ("5", "Models", "QSVM and VQC, checked against SVM and Random Forest", "#ff7aa8"),
                     ("6", "Report", "share of windows flagged → graded outcome with uncertainty", "#f5b94a")]
            for col, (n, t, d, colr), i in zip(st.columns(6), steps, range(6)):
                col.markdown(ui.step(n, t, d, colr, delay=0.07 * i), unsafe_allow_html=True)
            st.markdown("")
            lk = csv(f"leakage_{W}s.csv")
            k = st.columns(4)
            k[0].markdown(stat(None, "people in the training data (14 patients, 14 healthy)", num=28, delay=0.1), unsafe_allow_html=True)
            k[1].markdown(stat(None, f"accuracy on unseen people, {R.DISPLAY[primary]}", num=pf.subject_acc, suffix="%", a="#ff9b54", b="#ff7aa8", delay=0.2) if pf is not None else stat("—", ""), unsafe_allow_html=True)
            k[2].markdown(stat(f"{lk.accuracy.iloc[0]:.0f}% → {lk.accuracy.iloc[1]:.0f}%" if lk is not None else "—", "random window split vs honest leave-one-person-out", a="#9b8cff", b="#6aa3ff", delay=0.3), unsafe_allow_html=True)
            k[3].markdown(stat("3 zones", "low · borderline · elevated, never a bare yes/no", a="#f5b94a", b="#3dd6b0", delay=0.4), unsafe_allow_html=True)
            st.markdown("")
            st.info("Choose a recording above and press **Run screening**. To test the model fairly, use a recording it has never seen "
                    "(a person from outside the 28), or tick *Treat as unseen* for one of the 28.", icon="👆")
        # ---------------------------------------------------------- result
        else:
            name = st.session_state["res_name"]
            s = R.summarize(r, primary)
            z = R.ZONES[s["zone"]]
            zc = ui.ZC[s["zone"]]
            qn, _, qf = s["quality"]
            qc = {"Good": ui.ZC["low"], "Fair": ui.ZC["mid"], "Poor": ui.ZC["high"]}[qn]
            ac = ui.ZC["low"] if s["agree"] == s["n_models"] else (ui.ZC["mid"] if s["agree"] >= s["n_models"] / 2 else ui.ZC["high"])
            if r["in_training"]:
                st.warning("This recording is one of the 28 the final model was trained on, so the result is over-confident and is **not** a fair test. "
                           "Tick *Treat as unseen*, or use a new recording.", icon="⚠️")
            if r.get("excluded"):
                st.success(f"Genuinely unseen: the models were retrained on the other 27 people without {r['excluded']}, then asked about this recording.", icon="✅")

            left, right = st.columns([3, 2], vertical_alignment="center")
            with left:
                st.markdown(
                    f"<div class='outcome' style='--zc:{zc}'>"
                    f"<div class='lab'>SCREENING OUTCOME · {name}</div>"
                    f"<div class='head'>{z['head']}</div>"
                    f"<div class='body'>{z['text']} <b>{s['p'] * 100:.0f}%</b> of the {s['n']} analysed windows were flagged by {R.DISPLAY[primary]} "
                    f"(95% range {s['lo'] * 100:.0f}–{s['hi'] * 100:.0f}%).</div>"
                    f"{ui.zone_bar(s['p'], s['lo'], s['hi'], zc)}"
                    f"<div style='margin-top:12px'><span class='badge' style='background:{qc}'>Signal quality: {qn}</span>"
                    f"<span class='badge' style='background:{ac}'>Model agreement: {s['agree']} of {s['n_models']}</span></div>"
                    f"<div class='adv'>{z['advice']}</div></div>", unsafe_allow_html=True)
            with right:
                ui.show_html(ui.gauge_html(s["p"], s["lo"], s["hi"], zc), 246)

            a, b = st.columns([3, 2])
            with a:
                rows = ""
                for i, (m, v) in enumerate(r["verdicts"].items()):
                    zk = ui.ZC[s["zones"][m]]
                    star = " ★" if m == primary else ""
                    rows += (f"<div class='mrow'><div class='nm'>{R.DISPLAY.get(m, m)}{star}</div><div class='bar'><div class='fill' style='width:{v['flagged'] * 100:.0f}%;background:{zk};animation-delay:{0.15 * i:.2f}s'></div></div>"
                             f"<div class='pc' style='color:{zk}'>{v['flagged'] * 100:.0f}%</div></div>")
                st.markdown("<div class='card'><div class='tag' style='margin-bottom:6px'>DO THE OTHER MODELS AGREE?</div>" + rows +
                            "<div class='sub' style='margin-top:6px'>Share of windows each model flagged. Bar colour = zone. ★ = model used for the result.</div></div>", unsafe_allow_html=True)
            with b:
                ref = s["ref"]
                vr = ""
                if ref is not None:
                    for _, x in ref.iterrows():
                        tot = int(x.healthy + x.patients)
                        txt = f"{int(x.patients)} of {tot} people were patients" if tot else "nobody landed here"
                        vr += f"<div class='vrow'><span class='badge' style='background:{ui.ZC[x.zone]};min-width:112px;text-align:center'>{R.ZONES[x.zone]['name']}</span>{txt}</div>"
                st.markdown("<div class='card'><div class='tag' style='margin-bottom:8px'>WHAT HAPPENED IN VALIDATION</div>" + vr +
                            "<div class='sub' style='margin-top:6px'>The 28 validation people, sorted into the same three zones by this model. Small numbers: a rough guide.</div></div>", unsafe_allow_html=True)

            # ---- dropdowns
            P = r["preds"][primary]
            with st.expander("🧬  Window by window: where the model saw the pattern", expanded=True):
                fig, ax = plt.subplots(figsize=(11, 0.9))
                ax.imshow(P[None, :], aspect="auto", cmap=matplotlib.colors.ListedColormap(["#2f5d9e", ORANGE]), vmin=0, vmax=1)
                ax.set_yticks([]); ax.set_xticks(range(0, len(P), max(1, len(P) // 10))); ax.set_xticklabels(range(1, len(P) + 1, max(1, len(P) // 10)))
                ax.set_xlabel("analysed window (spread across the recording)")
                for sp in ax.spines.values():
                    sp.set_visible(False)
                fig.tight_layout(); fig_show(fig)
                st.caption("Blue = healthy-like window, orange = schizophrenia-like window.")

            with st.expander("📋  Recording details and report"):
                c1, c2 = st.columns([3, 2])
                c1.markdown(f"**{r['n_windows']}** windows cut · **{r['n_clean']}** clean ({qf * 100:.0f}%) · **{len(r['picks'])}** analysed  \n"
                            f"{r['n_flat']} flat and {r['n_spike']} spiking windows dropped · window length {r['window_sec']} s")
                c2.download_button("⬇ Download one-page report (HTML)", R.report_html(r, name, primary, s), file_name=f"screening_report_{Path(name).stem}.html",
                                   mime="text/html", width="stretch")
                c2.caption("Open it in a browser and print to PDF.")

            with st.expander("🔬  See the evidence behind this result"):
                S = st.tabs(["Signal", "Entropy", "Features → qubits", "All model votes"])
                picks, sel = r["picks"], r["channels_selected"]
                with S[0]:
                    i = st.slider("Analysed window", 1, len(picks), 1, key="sw")
                    t0 = int(picks[i - 1]) * r["window_sec"]
                    fig_show(stack_plot(r["windows"][i - 1], r["channels_all"], sel, t0, f"{name} · seconds {t0 + 1}–{t0 + r['window_sec']} · orange = channels the model uses"))
                with S[1]:
                    E = r["entropy"].drop(columns="window")
                    mean = pd.DataFrame({e: [E[f"{e}_{c}"].mean() for c in sel] for e in ("perm", "sample", "fuzzy")}, index=sel).T
                    mean.index = ["Permutation", "Sample", "Fuzzy"]
                    fig, ax = plt.subplots(figsize=(10, 2.5))
                    im = ax.imshow(mean.values, aspect="auto", cmap="viridis")
                    ax.set_xticks(range(len(sel))); ax.set_xticklabels(sel); ax.set_yticks(range(3)); ax.set_yticklabels(mean.index)
                    for sp in ax.spines.values():
                        sp.set_visible(False)
                    fig.colorbar(im, ax=ax, fraction=0.02)
                    ax.set_title("Average entropy per channel in this recording", loc="left")
                    fig_show(fig)
                with S[2]:
                    ent_all = csv(f"entropy_features_{W}s.csv")
                    fu = r["features_used"]
                    if ent_all is not None:
                        fig, axs = plt.subplots(1, len(fu), figsize=(2.0 * len(fu), 3.0))
                        for ax, f in zip(np.atleast_1d(axs), fu):
                            g = ent_all.groupby(["subject", "label"])[f].mean().reset_index()
                            ax.boxplot([g[g.label == 0][f], g[g.label == 1][f]], widths=0.55, showfliers=False, medianprops=dict(color=INK),
                                       boxprops=dict(color="#7d8cab"), whiskerprops=dict(color="#7d8cab"), capprops=dict(color="#7d8cab"))
                            ax.axhline(r["entropy"][f].mean(), color=RED, lw=2)
                            ax.set_xticks([1, 2]); ax.set_xticklabels(["H", "SZ"]); ax.set_title(f"q{list(fu).index(f)} · {f}", fontsize=9)
                        fig.tight_layout(); fig_show(fig)
                        st.caption("Boxes: the 14 healthy (H) and 14 schizophrenia (SZ) people. Red line: this recording. The groups overlap a lot, which is why one recording can only be screened, never diagnosed.")
                with S[3]:
                    V = pd.DataFrame([{"Model": R.DISPLAY.get(m, m), "Windows flagged": f"{v['flagged'] * 100:.0f}%", "Zone": R.ZONES[s["zones"][m]]["name"],
                                       "Used for result": "★" if m == primary else ""} for m, v in r["verdicts"].items()])
                    st.dataframe(V, hide_index=True, width="stretch")
                    st.dataframe(pd.DataFrame(r["preds"], index=range(1, len(picks) + 1)).T.rename_axis("window →"), width="stretch")
            st.caption("Research prototype for a student design project, trained on 28 people. It is not a medical device and is not a diagnosis.")

# ================================================================== SIGNAL & FEATURES
with T[1]:
    view = st.radio("View", ["Browse recordings", "Channel selection", "Entropy features"], horizontal=True, label_visibility="collapsed")
    sf = OUT / f"selected_channels_{W}s.json"
    sel_names = json.load(open(sf)) if sf.exists() else []
    if view == "Browse recordings":
        files = sorted(config.DATA_DIR.glob("*.edf")) if config.DATA_DIR.exists() else []
        if not files:
            st.warning("No .edf files found in the data folder.")
        else:
            a, b = st.columns([1, 3])
            with a:
                f = st.selectbox("Subject", files, format_func=lambda p: f"{p.stem} ({'healthy' if p.stem.startswith('h') else 'schizophrenia'})")
                only = st.checkbox("Only the selected channels", value=False)
            X, bad = epochs_of(str(f))
            with b:
                wn = st.slider(f"Window (each is {W} s)", 1, len(X), 2)
            t0 = (wn - 1) * W
            chans = [c for c in config.CHANNELS if (c in sel_names or not only)]
            idx = [config.CHANNELS.index(c) for c in chans]
            fig_show(stack_plot(X[wn - 1][idx], chans, sel_names, t0, f"{f.stem} · window {wn} · seconds {t0 + 1}–{t0 + W} · orange = channels the model uses"))
            st.caption(f"{len(X)} windows in this recording, {int(bad.sum())} dropped as flat or spiking. "
                       + ("**This window would be dropped.**" if bad[wn - 1] else "This window is clean."))
    elif view == "Channel selection":
        cr = csv(f"channel_ranking_{W}s.csv")
        if cr is None:
            need("Stage 2", "python run_stage2_channel_select.py")
        else:
            st.markdown(f"Every channel is ranked by how well its permutation entropy separates healthy from schizophrenia people, repeated 28 times with one person left out each time. "
                        f"The {config.N_CHANNELS} that stay near the top are kept.")
            cr = cr.assign(separation=(cr.AUC - 0.5).abs()).sort_values("separation", ascending=False)
            a, b = st.columns([3, 2])
            with a:
                fig, ax = plt.subplots(figsize=(8, 4))
                ax.bar(cr.channel, cr.separation, color=[ui.ZC["low"] if s_ else "#44506b" for s_ in cr.selected])
                ax.set_ylabel("separation (|AUC − 0.5|)"); ax.set_title("How well each channel separates the groups", loc="left")
                fig_show(fig)
            with b:
                ui.show_html(ui.headmap_html(sel_names or list(cr[cr.selected].channel)), 330)
                with st.expander("Full channel ranking table"):
                    st.dataframe(cr.drop(columns="separation").rename(columns={"times_in_top": "times in top 5 (of 28)"}), hide_index=True, width="stretch", height=320)
    else:
        ent = csv(f"entropy_features_{W}s.csv")
        if ent is None:
            need("Stage 3", "python run_stage3_entropy.py")
        else:
            feats = [c for c in ent.columns if c not in ("subject", "label", "window")]
            a, b = st.columns([1, 2])
            with a:
                f = st.selectbox("Feature", feats, index=feats.index("perm_P4") if "perm_P4" in feats else 0)
                st.markdown("**Permutation**: variety of up/down patterns. **Sample / fuzzy**: how unpredictable the signal is. Higher = more irregular.")
                st.caption("No single feature separates the groups on its own (smallest p-value 0.12 across 27 features). The models need several together.")
            g = ent.groupby(["subject", "label"])[f].mean().reset_index()
            with b:
                fig, ax = plt.subplots(figsize=(7, 3.4))
                for lab, colr, x in ((0, BLUE, 1), (1, ORANGE, 2)):
                    v = g[g.label == lab][f].dropna()
                    ax.boxplot(v, positions=[x], widths=0.5, showfliers=False, medianprops=dict(color=INK))
                    ax.scatter(np.random.RandomState(0).normal(x, 0.06, len(v)), v, color=colr, s=34, zorder=3)
                ax.set_xticks([1, 2]); ax.set_xticklabels(["Healthy (14)", "Schizophrenia (14)"]); ax.set_title(f"{f}: one dot per person", loc="left")
                fig_show(fig)
            fr = csv(f"feature_ranking_{W}s.csv")
            if fr is not None:
                jf = OUT / f"selected_features_{W}s.json"
                chosen = json.load(open(jf)).get(config.REDUCTION, [])[:config.N_FEATURES] if jf.exists() else list(fr.head(config.N_FEATURES).feature)
                c1, c2 = st.columns([3, 2])
                with c1:
                    top = fr.sort_values("relieff", ascending=False).head(15)
                    fig, ax = plt.subplots(figsize=(7, 4))
                    ax.barh(top.feature[::-1], top.relieff[::-1], color=[ORANGE if x in chosen else "#5b6b8c" for x in top.feature[::-1]])
                    ax.set_xlabel("ReliefF weight"); ax.set_title("Top 15 features (orange = become qubits)", loc="left")
                    fig_show(fig)
                with c2:
                    st.markdown(f"**The {config.N_FEATURES} qubits** (chosen by {config.REDUCTION}):")
                    for i, n in enumerate(chosen):
                        st.markdown(f"`q{i}` &nbsp; {n}")
                    st.caption("Selection is redone in every validation round using the training people only, so the test person never influences it.")

# ================================================================== QUANTUM
with T[2]:
    q = st.columns(3)
    q[0].markdown(ui.step("1", "Encode", f"The {config.N_FEATURES} selected features become rotation angles on {config.N_FEATURES} qubits (ZZ feature map, {config.FEATURE_MAP_REPS} layers, {config.ENTANGLEMENT} entanglement).", "#6aa3ff"), unsafe_allow_html=True)
    q[1].markdown(ui.step("2", "Compare", "Two windows are similar when their quantum states overlap: K(a, b) = |⟨ψ(a)|ψ(b)⟩|². This is the quantum kernel.", "#9b8cff", 0.1), unsafe_allow_html=True)
    q[2].markdown(ui.step("3", "Classify", "QSVM: an ordinary SVM that uses this similarity. VQC: trainable rotations after the feature map, learned directly.", "#3dd6b0", 0.2), unsafe_allow_html=True)
    with st.expander("⚛️  Show the circuits", expanded=False):
        a, b = st.columns(2)
        if has(f"zz_feature_map_{W}s.png"):
            a.image(str(OUT / f"zz_feature_map_{W}s.png"), caption="ZZ feature map (circuit)")
        else:
            with a:
                need("Stage 5", "python run_stage5_quantum.py")
        if has(f"vqc_ansatz_{W}s.png"):
            b.image(str(OUT / f"vqc_ansatz_{W}s.png"), caption="VQC trainable part (RealAmplitudes, 18 parameters)")
    kz = OUT / f"quantum_kernel_{W}s.npz"
    if kz.exists():
        d = np.load(kz)
        K, y = d["K"], d["y"]
        o = np.argsort(y, kind="stable")
        same = y[:, None] == y[None, :]
        off = ~np.eye(len(y), dtype=bool)
        c1, c2 = st.columns([3, 2])
        with c1:
            fig, ax = plt.subplots(figsize=(6, 4.8))
            im = ax.imshow(K[o][:, o], cmap="viridis"); fig.colorbar(im, label="quantum similarity")
            nh = int((y == 0).sum())
            ax.axhline(nh - .5, color="w", lw=1); ax.axvline(nh - .5, color="w", lw=1)
            ax.set_title("Quantum kernel (healthy windows, then schizophrenia)", loc="left")
            fig_show(fig)
        with c2:
            st.metric("Similarity, same class", f"{K[same & off].mean():.3f}")
            st.metric("Similarity, different class", f"{K[~same].mean():.3f}")
            st.caption("A kernel that separated the groups well would show clearly higher similarity inside a class than between classes. The gap here is tiny: the quantum kernel works, but the signal is weak.")

# ================================================================== VALIDATION
with T[3]:
    s = csv(f"loso_summary_{W}s_{config.REDUCTION}.csv")
    if s is None:
        need("Stage 6", "python run_stage6_classify.py")
    else:
        v = csv(f"loso_summary_{W}s_vqc.csv")
        S = s.drop(columns="reduction", errors="ignore")
        if v is not None:
            S = pd.concat([S, v], ignore_index=True)
        order = ["QSVM", "VQC", "SVM (same windows)", "Random Forest (same windows)", "SVM (all windows)", "Random Forest (all windows)", "SVM (all features)", "Random Forest (all features)"]
        S = S.set_index("model").loc[[m for m in order if m in set(S.model)]].reset_index()
        lk = csv(f"leakage_{W}s.csv")
        q = S[S.model == "QSVM"].iloc[0]
        k = st.columns(4)
        k[0].metric("QSVM, unseen people", f"{q.subject_acc:.0f}%", help="Subject accuracy: one vote per person, majority of that person's windows")
        best = S[~S.model.str.contains("all features")].sort_values(["subject_acc", "window_acc"], ascending=False).iloc[0]
        k[1].metric("Best deployed model", f"{best.subject_acc:.0f}%", help=best.model)
        if lk is not None:
            k[2].metric("Random window split", f"{lk.accuracy.iloc[0]:.0f}%", help="Wrong way to test: the same person's windows are in training and testing")
            k[3].metric("Leave-one-person-out", f"{lk.accuracy.iloc[1]:.0f}%", help="Right way to test")
        st.caption("Every number below comes from people the model never saw. 50% is a coin flip; one person is worth 3.6 points, so gaps of a few points between models are noise.")
        a, b = st.columns(2)
        with a:
            fig, ax = plt.subplots(figsize=(6.5, 4.2))
            y_ = np.arange(len(S))[::-1]
            ax.barh(y_ + 0.19, S.subject_acc, 0.36, color=BLUE, label="Subject accuracy")
            ax.barh(y_ - 0.19, S.window_acc, 0.36, color="#3d5f95", label="Window accuracy")
            ax.axvline(50, color=RED, ls="--", lw=1.2); ax.text(50.5, y_.max() + 0.7, "chance", color=RED, fontsize=9)
            ax.set_yticks(y_); ax.set_yticklabels(S.model, fontsize=8.5); ax.set_xlim(0, 100)
            ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=8)
            ax.set_title("Accuracy on unseen people", loc="left")
            fig.tight_layout(); fig_show(fig)
        with b:
            rs = [csv(f"loso_results_{W}s_{config.REDUCTION}.csv"), csv(f"loso_results_{W}s_vqc.csv")]
            rs = [d[["model", "subject", "true", "subject_pred"]] for d in rs if d is not None]
            if rs:
                Rr = pd.concat(rs)
                Rr["ok"] = (Rr.subject_pred == Rr.true).astype(int)
                M = Rr.pivot(index="model", columns="subject", values="ok").reindex([m for m in order[:6] if m in set(Rr.model)])
                subj = sorted(M.columns, key=lambda c: (c[0] != "h", c))
                M = M[subj]
                fig, ax = plt.subplots(figsize=(6.5, 4.2))
                ax.imshow(M.values, aspect="auto", cmap=matplotlib.colors.ListedColormap(["#7a2e3a", "#1f8a6e"]), vmin=0, vmax=1)
                ax.set_yticks(range(len(M))); ax.set_yticklabels(M.index, fontsize=8)
                ax.set_xticks(range(len(subj))); ax.set_xticklabels(subj, rotation=90, fontsize=7)
                for sp in ax.spines.values():
                    sp.set_visible(False)
                ax.set_title("Each person: green = right, red = wrong", loc="left")
                fig.tight_layout(); fig_show(fig)
        st.dataframe(S.rename(columns={"model": "Model", "window_acc": "Window acc. %", "subject_acc": "Subject acc. %", "sensitivity": "Sensitivity %",
                                       "specificity": "Specificity %", "subjects_correct": "People correct"}), hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.1f") for c in ("Window acc. %", "Subject acc. %", "Sensitivity %", "Specificity %")})

        # --- did adding band power + connectivity help?
        ext = csv(f"loso_summary_{W}s_{config.REDUCTION}.csv", "extended_91features")
        if ext is not None:
            with st.expander("🧪  Did adding band power and connectivity help? (no)"):
                st.markdown("Stage 3b added 45 band-power and 19 connectivity features (PLV, PLI) to the 27 entropy features. "
                            "Everything was rerun the same way. **It did not help**, so the final models use entropy only.")
                C = S[["model", "subject_acc"]].merge(ext[["model", "subject_acc"]], on="model", suffixes=("_ent", "_ext"))
                C = C[C.model.isin(["SVM (all windows)", "Random Forest (all windows)"])]       # the QSVM was not rerun on the 91 features at 50 windows, so it is left out
                fig, ax = plt.subplots(figsize=(8, 3.4))
                x = np.arange(len(C))
                ax.bar(x - 0.2, C.subject_acc_ent, 0.4, color=BLUE, label="Entropy only (27 features, final)")
                ax.bar(x + 0.2, C.subject_acc_ext, 0.4, color="#5b6b8c", label="Entropy + band power + connectivity (91)")
                ax.axhline(50, color=RED, ls="--", lw=1)
                ax.set_xticks(x); ax.set_xticklabels([m.replace(" (", "\n(") for m in C.model], fontsize=8)
                ax.set_ylim(0, 100); ax.set_ylabel("subject accuracy %"); ax.legend(frameon=False, fontsize=8, loc="upper right")
                fig.tight_layout(); fig_show(fig)
                st.caption("With only 6 qubits, the extra features gave ReliefF more noise to pick from, and the picked features did not generalise to new people (all models fell to 50–57%).")
        sw = csv(f"qubit_sweep_{W}s.csv")
        if sw is not None:
            with st.expander("🚀  What made the quantum model better? (more windows per person)"):
                st.markdown("The QSVM used to be trained on only **25 windows per person** (a speed shortcut). Giving it **all 50** lifted it from about 64% to 75%. "
                            "More qubits did not help beyond 8, so the final model keeps 6 qubits.")
                sq = sw[sw.model == "QSVM"]
                fig, ax = plt.subplots(figsize=(8, 3.2))
                ks = sorted(sq.qubits.unique())
                for off_, per, colr in ((-0.2, 25, "#3d5f95"), (0.2, 50, BLUE)):
                    g = sq[sq.windows_per_person == per].set_index("qubits").reindex(ks)
                    ax.bar(np.arange(len(ks)) + off_, g.subject_acc, 0.4, color=colr, label=f"{per} windows per person")
                ax.axhline(50, color=RED, ls="--", lw=1)
                ax.set_xticks(range(len(ks))); ax.set_xticklabels([f"{k} qubits" for k in ks]); ax.set_ylim(0, 100); ax.set_ylabel("QSVM subject accuracy %")
                ax.legend(frameon=False, fontsize=8, loc="upper right"); fig.tight_layout(); fig_show(fig)
                st.caption("Leave-one-person-out, features chosen inside every round. 100 windows per person gave the same 75%, so accuracy levels off at 50. One person = 3.6 points.")
        allr = csv(f"loso_summary_{W}s_all.csv")
        if allr is not None and allr.reduction.nunique() > 1:
            with st.expander("Does the feature-selection method matter? (subject accuracy %)"):
                st.dataframe(allr.pivot(index="model", columns="reduction", values="subject_acc"), width="stretch",
                             column_config={c: st.column_config.NumberColumn(format="%.1f") for c in allr.reduction.unique()})
        st.info("**Why the honest numbers are lower than many papers.** A random window split puts the same person in training and testing, so the model recognises the person, "
                "not the illness. Leave-one-person-out removes that shortcut. That is the number that matters for screening a new patient.", icon="💡")
