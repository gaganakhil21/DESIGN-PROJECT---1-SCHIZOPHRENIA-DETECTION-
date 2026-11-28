"""Project settings. Change things here, not inside the code."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"          # the 28 .edf files (h01.edf ... h14.edf, s01.edf ... s14.edf)
OUT_DIR = ROOT / "outputs"        # everything the pipeline saves
OUT_DIR.mkdir(exist_ok=True)

# ---- Stage 1: preprocessing (same steps as the mentor's notebook) ----
WINDOW_SEC = 10                   # window length in seconds
LOW_HZ, HIGH_HZ = 0.1, 40         # band-pass filter
CHANNELS = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz",
            "C4", "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2"]

# ---- artifact removal: a window is dropped if ... ----
FLAT_SD_UV = 0.5                  # ... any channel is flat (std below this, in microvolts)
SPIKE_UV = 300                    # ... any sample goes beyond +-this many microvolts

# ---- Stage 2: channel selection ----
N_CHANNELS = 9                    # how many of the 19 channels to keep
TOP_FOR_STABILITY = 5             # a channel "counts" in a round if it lands in this many top places

# ---- Stage 3: entropy extraction ----
ENTROPY_BUDGET_SEC = 500          # seconds of signal used per subject (windows per subject = this / WINDOW_SEC)
N_JOBS = -1                       # CPU cores to use (-1 = all of them)

# ---- Stage 4: feature reduction (27 entropy features -> N_FEATURES, one per qubit) ----
N_FEATURES = 6                    # number of features / qubits
REDUCTION = "relieff"              # "mrmr", "relieff" or "pca" (stage 5/6 compare all of them anyway)

# ---- Stage 5: quantum encoding ----
Q_PER_SUBJECT = 50                # windows per subject sent through the quantum circuit (50 = all of them at 10 s; 25 was a speed shortcut that cost ~10 points)
FEATURE_MAP_REPS = 2              # layers of the ZZ feature map
ENTANGLEMENT = "linear"           # which qubits are linked: "linear" (neighbours) or "full" (all pairs)
ANGLE_SCALE = 0.5                 # features are scaled to 0..(pi x ANGLE_SCALE); smaller = smoother kernel

# ---- Stage 6: classifiers (leave-one-subject-out) ----
SVM_C = 1.0                       # strength of the SVM penalty (same value used for the classical and the quantum kernel SVM)
RF_TREES = 200                    # trees in the Random Forest baseline

# ---- Stage 7: VQC (trainable quantum circuit) ----
VQC_REPS = 2                      # layers of trainable rotations (more layers = more trainable angles)
VQC_MAXITER = 400                 # optimiser steps per start
VQC_RESTARTS = 4                  # random starting angles tried; the one with the lowest training loss is kept

# ---- Stage 3b: which features the later stages use ----
FEATURE_SET = "entropy"           # final choice: entropy only (band power + connectivity did not help, see outputs/extended_91features). "all" = entropy + band power + connectivity (needs stage 3b)
