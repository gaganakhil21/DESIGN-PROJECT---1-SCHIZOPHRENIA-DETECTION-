"""Run:  python run_stage1_preprocess.py            (uses WINDOW_SEC from config.py)
        python run_stage1_preprocess.py 2 5 10     (several window sizes, one after another)"""
import sys
from src.preprocess import run

if __name__ == "__main__":
    sizes = [float(a) if "." in a else int(a) for a in sys.argv[1:]] or [None]
    for w in sizes:
        run(w)
