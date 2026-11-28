"""Run:  python run_stage4_features.py            (window length from config.py)
        python run_stage4_features.py 5 10"""
import sys
from src.features import run

if __name__ == "__main__":
    sizes = [float(a) if "." in a else int(a) for a in sys.argv[1:]] or [None]
    for w in sizes:
        run(w)
