"""Run:  python run_stage5_quantum.py            (window length from config.py)
        python run_stage5_quantum.py 5 10
Needs qiskit:  pip install qiskit pylatexenc"""
import sys
from src.quantum import run

if __name__ == "__main__":
    sizes = [float(a) if "." in a else int(a) for a in sys.argv[1:]] or [None]
    for w in sizes:
        run(w)
