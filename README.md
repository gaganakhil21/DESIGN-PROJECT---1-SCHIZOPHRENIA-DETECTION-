# Early Schizophrenia Detection from Resting-State EEG (quantum entropy features + quantum ML)

## Run the dashboard
    python -m streamlit run app.py
(open the project folder in VS Code, then run the line above; the browser opens by itself)

## Stages (each saves into outputs/, the dashboard only reads those files)
    python run_stage1_preprocess.py      # filter + cut windows + drop bad windows
    python run_stage2_channel_select.py  # 19 -> 9 channels
    python run_stage3_entropy.py         # permutation / sample / fuzzy entropy  (slowest)
    python run_stage3b_spectral.py       # OPTIONAL: band power + connectivity (PLV, PLI); needed only if FEATURE_SET = "all"
    python run_stage4_features.py        # features -> 6
    python run_stage5_quantum.py         # ZZ feature map + quantum kernel
    python run_stage6_classify.py        # QSVM vs SVM vs Random Forest, leave-one-subject-out (+ saves final model)
    python run_stage7_vqc.py             # trainable quantum circuit (VQC)
    python screen_edf.py data/s01.edf    # screen one recording from the command line
All settings (window length, number of channels / features / qubits, quantum settings, FEATURE_SET) are in config.py.

## Stage 3b result (band power + connectivity)
Added 45 band-power and 19 connectivity features (91 in total with the entropies) and reran stages 4-6.
It did NOT help: with 6 qubits every model fell to 50-57% on unseen people (entropy only: 57-75%).
So config.FEATURE_SET = "entropy" is the final choice. The comparison is in outputs/extended_91features/ and in the dashboard's Validation tab.

## Dashboard (4 tabs)
1. Screening: upload an .edf or pick one -> graded outcome (low / borderline / elevated) with the share of windows flagged, a 95% range,
   signal quality, agreement of the four models, what happened in validation, and a downloadable one-page report.
2. Signal & features: browse windows, channel selection, entropy features.
3. Quantum model: ZZ feature map, VQC circuit, quantum kernel.
4. Validation: leave-one-subject-out results, random split vs honest split, and the band-power/connectivity comparison.

## Demo script (5 minutes)
1. Screening tab, empty state: the six steps and the headline numbers.
2. Run a recording, tick "Treat as unseen" for h01-s14 (or upload a recording from outside the 28) -> read the outcome card, the cross-check bars, open "See the evidence".
3. Signal & features: move the window slider (orange = the 9 selected channels).
4. Validation: the table, then random split vs leave-one-person-out (why 90%+ papers mislead), then the band-power comparison.

## Quantum model update (QSVM 64% -> 75% on unseen people)
The QSVM was only trained on 25 windows per person (config.Q_PER_SUBJECT, a speed shortcut). Now it uses all 50: QSVM 75.0% (sens 78.6, spec 71.4), same as the best classical model.
More qubits did not help (6: 75.0, 8: 78.6, 10: 71.4, 12: 67.9) and 100 windows per person gave the same 75%, so the model stays at 6 qubits / 50 windows.
The VQC stays near chance (54%) even with 4 random starts, so it is reported but not relied on. Script: run_qubit_sweep.py.
After unzipping, rerun:  stage 4, 5, 6, 7  (stage 3 does not need to be repeated)

## Honest summary
Accuracy on unseen subjects is about 55-75% (subject level). The QSVM (75%) matches the classical models, it does not beat them. One person = 3.6 points, so differences of 1-2 people are noise.
Files h01-s14 were used to train the final model, so screening them without "Treat as unseen" gives over-confident answers.
Research prototype, not a diagnostic tool.

## Website (Vercel-style front end)

The `web/` folder is a React site. The Python side (`api.py`) runs the real models on your laptop.

**Run everything locally (safest for the demo)**
1. `python -m pip install -r requirements.txt`
2. Re-run Stages 4-7 if you changed anything, then `python export_web_data.py` (writes `web/public/data/*.json`).
3. Terminal 1 (project folder): `python -m uvicorn api:app --port 8000`
4. Terminal 2: `cd web`, `npm install`, `npm run dev`, open http://localhost:5173

The pill at the top right shows "Live" when the backend is reachable. "Instant - stored" works without the backend.

**Put it on Vercel**
- Push the project to GitHub, import it on vercel.com, set **Root Directory = web**. Or: `cd web` then `npx vercel`.
- The stored views (results, method, saved person reports) work for anyone with the link.
- "Live - run models" still needs `api.py` running on your laptop. Chrome may ask "allow access to local network"; click Allow. Safari blocks it, so demo in Chrome, or run locally.
- If your backend is at another address, click the status pill and type it in.
