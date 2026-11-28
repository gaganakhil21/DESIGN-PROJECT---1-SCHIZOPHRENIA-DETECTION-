"""Run:  python run_stage3b_spectral.py          (window length from config.py)
Adds band power + connectivity features to the entropy features -> outputs/all_features_<W>s.csv
Run it after stage 3 and before stage 4/5/6/7 (when config.FEATURE_SET = "all")."""
import sys
from src.spectral import run

if __name__ == "__main__":
    sizes = [float(a) if "." in a else int(a) for a in sys.argv[1:]] or [None]
    for w in sizes:
        run(w)
