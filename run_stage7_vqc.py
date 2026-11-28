"""Run:  python run_stage7_vqc.py        (window length from config.py; run stage 6 first, it makes the model file this uses)"""
import sys
from src.vqc import run

if __name__ == "__main__":
    w = sys.argv[1] if len(sys.argv) > 1 else None
    run((float(w) if "." in w else int(w)) if w else None)
