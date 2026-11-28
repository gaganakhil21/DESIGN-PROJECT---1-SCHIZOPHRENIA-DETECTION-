"""Run:  python run_stage2_channel_select.py            (window length from config.py)
        python run_stage2_channel_select.py 5 10       (several window sizes)"""
import sys
from src.channel_select import run

if __name__ == "__main__":
    sizes = [float(a) if "." in a else int(a) for a in sys.argv[1:]] or [None]
    for w in sizes:
        run(w)
