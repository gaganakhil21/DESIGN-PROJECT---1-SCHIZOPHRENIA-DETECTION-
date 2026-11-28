"""Run:  python run_stage6_classify.py                  (window length + feature selection from config.py)
        python run_stage6_classify.py 10 --compare      (also repeats it for mrmr, relieff and pca: takes about 3x longer)"""
import sys
import config
from src.classify import run

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    w = (float(args[0]) if "." in args[0] else int(args[0])) if args else None
    run(w, ["relieff", "mrmr", "pca"] if "--compare" in sys.argv else None)
