"""Turns a screening result into a graded report (risk zone, uncertainty, model agreement, validation context).
Used by the dashboard (app.py) and for the downloadable one-page report."""
import html
import datetime
import numpy as np
import pandas as pd
import config

LOW_MAX, HIGH_MIN = 0.40, 0.60            # share of windows flagged: below / between / above these = low / borderline / elevated
ZONES = {
    "low":  dict(name="Low likelihood", color="#1F6E5C", head="Low likelihood of the schizophrenia-group pattern",
                 text="Most analysed windows look like the healthy training group.",
                 advice="No follow-up suggested by this screen alone. A screening result never rules anything out."),
    "mid":  dict(name="Borderline", color="#B7791F", head="Inconclusive: borderline pattern",
                 text="The windows are split between the healthy and schizophrenia patterns, so the model cannot lean either way.",
                 advice="Treat as no result. A longer recording or a second recording would be needed."),
    "high": dict(name="Elevated likelihood", color="#B3261E", head="Elevated likelihood of the schizophrenia-group pattern",
                 text="Most analysed windows look like the schizophrenia training group.",
                 advice="If there are clinical concerns, this is a reason to look further. It is not a diagnosis."),
}
DISPLAY = {"QSVM": "QSVM (quantum kernel)", "VQC": "VQC (variational quantum)",
           "SVM (all windows)": "SVM (classical)", "Random Forest (all windows)": "Random Forest (classical)"}


def zone_of(p):
    return "low" if p < LOW_MAX else ("high" if p > HIGH_MIN else "mid")


def wilson(k, n, z=1.96):
    """95% interval for a share k/n (windows from one recording are correlated, so this is a floor on the real uncertainty)"""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def quality(n_clean, n_windows):
    f = n_clean / max(n_windows, 1)
    return ("Good", "#1F6E5C", f) if f >= 0.7 else (("Fair", "#B7791F", f) if f >= 0.4 else ("Poor", "#B3261E", f))


def _read(name):
    p = config.OUT_DIR / name
    return pd.read_csv(p) if p.exists() else None


def perf(model, window_sec=None):
    """leave-one-subject-out numbers for a model (None if not available)"""
    w = window_sec or config.WINDOW_SEC
    parts = [_read(f"loso_summary_{w}s_{config.REDUCTION}.csv"), _read(f"loso_summary_{w}s_vqc.csv")]
    S = pd.concat([x for x in parts if x is not None], ignore_index=True) if any(x is not None for x in parts) else None
    if S is None or model not in set(S.model):
        return None
    return S[S.model == model].iloc[0]


def zone_reference(model, window_sec=None):
    """For the 28 validation subjects: how many healthy / schizophrenia subjects fell in each zone for this model."""
    w = window_sec or config.WINDOW_SEC
    parts = [_read(f"loso_results_{w}s_{config.REDUCTION}.csv"), _read(f"loso_results_{w}s_vqc.csv")]
    R = pd.concat([x for x in parts if x is not None], ignore_index=True) if any(x is not None for x in parts) else None
    if R is None or model not in set(R.model):
        return None
    R = R[R.model == model].copy()
    R["zone"] = R.frac_pred_SZ.map(zone_of)
    rows = []
    for z in ("low", "mid", "high"):
        g = R[R.zone == z]
        rows.append(dict(zone=z, healthy=int((g.true == 0).sum()), patients=int((g.true == 1).sum())))
    return pd.DataFrame(rows)


def zone_bar_html(p, lo, hi, color):
    """horizontal bar: three zones, a marker at p and the 95% range"""
    return (
        "<div style='position:relative;margin:34px 0 4px 0'>"
        f"<div style='position:absolute;top:-26px;left:{p * 100:.1f}%;transform:translateX(-50%);font-weight:800;font-size:15px;color:{color}'>{p * 100:.0f}%</div>"
        "<div style='display:flex;height:16px;border-radius:8px;overflow:hidden'>"
        f"<div style='width:{LOW_MAX * 100:.0f}%;background:{ZONES['low']['color']}'></div>"
        f"<div style='width:{(HIGH_MIN - LOW_MAX) * 100:.0f}%;background:{ZONES['mid']['color']}'></div>"
        f"<div style='width:{(1 - HIGH_MIN) * 100:.0f}%;background:{ZONES['high']['color']}'></div></div>"
        f"<div style='position:absolute;top:3px;left:{lo * 100:.1f}%;width:{max((hi - lo) * 100, 0.8):.1f}%;height:10px;background:rgba(255,255,255,.55);border-radius:5px'></div>"
        f"<div style='position:absolute;top:-5px;left:{p * 100:.1f}%;width:4px;height:26px;margin-left:-2px;background:#1B2430;border-radius:2px'></div>"
        "</div>"
        "<div style='display:flex;font-size:11px;color:#6B7686'>"
        f"<div style='width:{LOW_MAX * 100:.0f}%'>0% · healthy-like</div>"
        f"<div style='width:{(HIGH_MIN - LOW_MAX) * 100:.0f}%;text-align:center'>borderline</div>"
        f"<div style='width:{(1 - HIGH_MIN) * 100:.0f}%;text-align:right'>schizophrenia-like · 100%</div></div>")


def summarize(r, primary):
    """everything the report needs, from a predict.screen() result"""
    v = r["verdicts"]
    p = v[primary]["flagged"]
    n = len(r["picks"])
    lo, hi = wilson(round(p * n), n)
    z = zone_of(p)
    zs = {m: zone_of(x["flagged"]) for m, x in v.items()}
    agree = sum(1 for m in zs if zs[m] == z)
    return dict(p=p, n=n, lo=lo, hi=hi, zone=z, zones=zs, agree=agree, n_models=len(zs),
                perf=perf(primary, r["window_sec"]), ref=zone_reference(primary, r["window_sec"]), quality=quality(r["n_clean"], r["n_windows"]))


def report_html(r, name, primary, s):
    z = ZONES[s["zone"]]
    qn, qc, qf = s["quality"]
    pf = s["perf"]
    rows = "".join(
        f"<tr><td>{html.escape(DISPLAY.get(m, m))}</td><td>{x['flagged'] * 100:.0f}%</td><td>{ZONES[s['zones'][m]]['name']}</td></tr>" for m, x in r["verdicts"].items())
    perf_txt = (f"On 28 people the model had never seen: subject accuracy {pf.subject_acc:.0f}%, sensitivity {pf.sensitivity:.0f}%, specificity {pf.specificity:.0f}% "
                "(one person is worth 3.6 points; chance is 50%).") if pf is not None else ""
    feats = "".join(f"<tr><td>{html.escape(f)}</td><td>{r['entropy'][f].mean():.3f}</td></tr>" for f in r["features_used"])
    warn = ("<p style='background:#FFF4E5;border:1px solid #E7B66B;padding:8px 12px;border-radius:8px'>This recording was part of the training data, so the result is over-confident. "
            "It is not a fair test.</p>") if r.get("in_training") else ""
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>EEG screening report: {html.escape(name)}</title>
<style>body{{font-family:Segoe UI,Helvetica,Arial,sans-serif;color:#1B2430;max-width:780px;margin:30px auto;padding:0 20px;line-height:1.45}}
h1{{font-size:22px;margin:0}} h2{{font-size:15px;margin:22px 0 6px;border-bottom:1px solid #D7DEE8;padding-bottom:4px}}
table{{border-collapse:collapse;width:100%;font-size:14px}} td,th{{border-bottom:1px solid #E6EBF2;padding:6px 8px;text-align:left}}
.box{{border:2px solid {z['color']};background:{z['color']}12;border-radius:12px;padding:16px 20px}}
.small{{font-size:12px;color:#6B7686}}</style></head><body>
<h1>Resting-state EEG screening report</h1>
<div class="small">Recording: <b>{html.escape(name)}</b> · generated {datetime.datetime.now():%d %b %Y, %H:%M} · {r['window_sec']} s windows · research prototype</div>
{warn}
<h2>Outcome</h2>
<div class="box"><div style="font-size:22px;font-weight:800;color:{z['color']}">{z['head']}</div>
<div>{z['text']}</div>
<div style="margin-top:8px"><b>{s['p'] * 100:.0f}%</b> of {s['n']} analysed windows were flagged by {html.escape(DISPLAY.get(primary, primary))}
(95% range {s['lo'] * 100:.0f}–{s['hi'] * 100:.0f}%). Zones: below {LOW_MAX * 100:.0f}% low, {LOW_MAX * 100:.0f}–{HIGH_MIN * 100:.0f}% borderline, above {HIGH_MIN * 100:.0f}% elevated.</div>
<div style="margin-top:8px"><i>{z['advice']}</i></div></div>
<h2>Recording quality</h2>
<p>{qn}: {r['n_clean']} of {r['n_windows']} windows were clean ({qf * 100:.0f}%); {r['n_flat']} flat and {r['n_spike']} with spikes were dropped. {len(r['picks'])} clean windows were analysed.</p>
<h2>Model agreement ({s['agree']} of {s['n_models']} models in the same zone)</h2>
<table><tr><th>Model</th><th>Windows flagged</th><th>Zone</th></tr>{rows}</table>
<h2>Features the models use (mean over analysed windows)</h2><table><tr><th>Feature</th><th>Value</th></tr>{feats}</table>
<h2>How reliable is this?</h2><p>{perf_txt} The groups overlap strongly, so a single recording can be screened but never diagnosed.</p>
<p class="small">Research prototype for a student design project. Trained on 28 people (14 patients, 14 healthy). It is not a medical device and cannot replace a clinician.</p>
</body></html>"""
